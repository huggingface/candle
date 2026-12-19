#![cfg(feature = "vulkan")]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use candle::quantized::gguf_file;
use candle::{Device, Storage, Tensor, VulkanDevice};
use candle_transformers::models::quantized_gemma3::ModelWeights as Gemma3;
use candle_transformers::models::quantized_qwen3::ModelWeights as Qwen3;

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvGuard {
    key: &'static str,
    previous: Option<String>,
}

impl EnvGuard {
    fn set(key: &'static str, value: &str) -> Self {
        let previous = std::env::var(key).ok();
        std::env::set_var(key, value);
        Self { key, previous }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        match &self.previous {
            Some(value) => std::env::set_var(self.key, value),
            None => std::env::remove_var(self.key),
        }
    }
}

fn find_file(dir: &Path, filename: &str, depth: usize) -> Option<PathBuf> {
    if depth == 0 {
        return None;
    }
    let entries = std::fs::read_dir(dir).ok()?;
    let mut dirs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            dirs.push(path);
        } else if path.file_name().and_then(|name| name.to_str()) == Some(filename) {
            return Some(path);
        }
    }
    for dir in dirs {
        if let Some(found) = find_file(&dir, filename, depth - 1) {
            return Some(found);
        }
    }
    None
}

fn find_model(env_key: &str, filename: &str) -> Option<PathBuf> {
    if let Some(path) = std::env::var_os(env_key) {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }
    let mut roots = Vec::new();
    if let Some(home) = std::env::var_os("HOME") {
        roots.push(PathBuf::from(home).join(".cache/huggingface/hub"));
    }
    roots.push(PathBuf::from("/root/.cache/huggingface/hub"));
    roots.push(PathBuf::from("/home/andres/.cache/huggingface/hub"));
    for root in roots {
        if let Some(found) = find_file(&root, filename, 4) {
            return Some(found);
        }
    }
    None
}

fn vulkan_device() -> std::result::Result<Device, Box<dyn std::error::Error>> {
    let gpu_id = std::env::var("CANDLE_VULKAN_TEST_GPU")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0);
    Ok(Device::Vulkan(VulkanDevice::new(gpu_id)?))
}

fn load_qwen3(
    path: &Path,
    device: &Device,
) -> std::result::Result<Qwen3, Box<dyn std::error::Error>> {
    let mut file = std::fs::File::open(path)?;
    let content = gguf_file::Content::read(&mut file).map_err(|e| e.with_path(path))?;
    let model = Qwen3::from_gguf(content, &mut file, device)?;
    Ok(model)
}

fn load_gemma3(
    path: &Path,
    device: &Device,
) -> std::result::Result<Gemma3, Box<dyn std::error::Error>> {
    let mut file = std::fs::File::open(path)?;
    let content = gguf_file::Content::read(&mut file).map_err(|e| e.with_path(path))?;
    let model = Gemma3::from_gguf(content, &mut file, device)?;
    Ok(model)
}

fn prompt_ids(len: usize) -> Vec<u32> {
    (0..len).map(|i| 10 + (i as u32 * 37) % 400).collect()
}

fn run_greedy_qwen(
    model: &mut Qwen3,
    device: &Device,
    prompt: &[u32],
    max_tokens: usize,
    eos: Option<u32>,
) -> candle::Result<Vec<u32>> {
    let input = Tensor::new(prompt, device)?.unsqueeze(0)?;
    let mut next = model.forward_greedy(&input, 0)?.to_scalar::<u32>()?;
    let mut generated = vec![next];
    for index in 0..max_tokens.saturating_sub(1) {
        if eos == Some(next) {
            break;
        }
        let input = Tensor::new(&[next], device)?.unsqueeze(0)?;
        next = model
            .forward_greedy(&input, prompt.len() + index)?
            .to_scalar::<u32>()?;
        generated.push(next);
    }
    Ok(generated)
}

fn run_greedy_gemma(
    model: &mut Gemma3,
    device: &Device,
    prompt: &[u32],
    max_tokens: usize,
    eos: Option<u32>,
) -> candle::Result<Vec<u32>> {
    let input = Tensor::new(prompt, device)?.unsqueeze(0)?;
    let mut next = model.forward_greedy(&input, 0)?.to_scalar::<u32>()?;
    let mut generated = vec![next];
    for index in 0..max_tokens.saturating_sub(1) {
        if eos == Some(next) {
            break;
        }
        let input = Tensor::new(&[next], device)?.unsqueeze(0)?;
        next = model
            .forward_greedy(&input, prompt.len() + index)?
            .to_scalar::<u32>()?;
        generated.push(next);
    }
    Ok(generated)
}

fn run_pipelined_qwen(
    model: &mut Qwen3,
    device: &Device,
    prompt: &[u32],
    max_tokens: usize,
    eos: Option<u32>,
) -> candle::Result<Vec<u32>> {
    let vd = match device {
        Device::Vulkan(vd) => vd,
        _ => unreachable!("vulkan device"),
    };
    let input = Tensor::new(prompt, device)?.unsqueeze(0)?;
    let mut next = model.forward_greedy(&input, 0)?.to_scalar::<u32>()?;
    let mut generated = vec![next];
    if max_tokens <= 1 || eos == Some(next) {
        return Ok(generated);
    }
    let mut input = Tensor::new(&[next], device)?.unsqueeze(0)?;
    let mut pending: Option<candle::PipedId> = None;
    for index in 0..max_tokens - 1 {
        let id = model.forward_greedy(&input, prompt.len() + index)?;
        let (id_storage_ref, _) = id.storage_and_layout();
        let id_storage = match &*id_storage_ref {
            Storage::Vulkan(storage) => storage,
            _ => unreachable!("vulkan token storage"),
        };
        input = id.unsqueeze(0)?.unsqueeze(0)?;
        let piped = vd.submit_id_readback(id_storage)?;
        if let Some(previous) = pending.take() {
            next = previous.wait()?;
            generated.push(next);
            if eos == Some(next) {
                piped.wait()?;
                return Ok(generated);
            }
        }
        pending = Some(piped);
    }
    if let Some(pending) = pending {
        next = pending.wait()?;
        generated.push(next);
    }
    Ok(generated)
}

fn run_pipelined_gemma(
    model: &mut Gemma3,
    device: &Device,
    prompt: &[u32],
    max_tokens: usize,
    eos: Option<u32>,
) -> candle::Result<Vec<u32>> {
    let vd = match device {
        Device::Vulkan(vd) => vd,
        _ => unreachable!("vulkan device"),
    };
    let input = Tensor::new(prompt, device)?.unsqueeze(0)?;
    let mut next = model.forward_greedy(&input, 0)?.to_scalar::<u32>()?;
    let mut generated = vec![next];
    if max_tokens <= 1 || eos == Some(next) {
        return Ok(generated);
    }
    let mut input = Tensor::new(&[next], device)?.unsqueeze(0)?;
    let mut pending: Option<candle::PipedId> = None;
    for index in 0..max_tokens - 1 {
        let id = model.forward_greedy(&input, prompt.len() + index)?;
        let (id_storage_ref, _) = id.storage_and_layout();
        let id_storage = match &*id_storage_ref {
            Storage::Vulkan(storage) => storage,
            _ => unreachable!("vulkan token storage"),
        };
        input = id.unsqueeze(0)?.unsqueeze(0)?;
        let piped = vd.submit_id_readback(id_storage)?;
        if let Some(previous) = pending.take() {
            next = previous.wait()?;
            generated.push(next);
            if eos == Some(next) {
                piped.wait()?;
                return Ok(generated);
            }
        }
        pending = Some(piped);
    }
    if let Some(pending) = pending {
        next = pending.wait()?;
        generated.push(next);
    }
    Ok(generated)
}

#[test]
fn qwen3_graph_decode_matches_non_graph() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(path) = find_model("CANDLE_TEST_QWEN3_GGUF", "Qwen3-0.6B-Q4_K_M.gguf") else {
        eprintln!("skipping qwen3 graph decode test: model file not found");
        return Ok(());
    };
    let device = vulkan_device()?;
    let mut model = load_qwen3(&path, &device)?;

    let cases: Vec<(Vec<u32>, usize)> = vec![
        (prompt_ids(1), 6),
        (prompt_ids(7), 8),
        (prompt_ids(35), 5),
        (prompt_ids(131), 4),
    ];

    // Reference non-graph run with the feature gate disabled.
    let _off = EnvGuard::set("CANDLE_VULKAN_GRAPH", "0");
    let mut references = Vec::new();
    for (prompt, max_tokens) in &cases {
        model.clear_kv_cache();
        let generated = run_greedy_qwen(&mut model, &device, prompt, *max_tokens, None)?;
        assert!(!model.decode_graph_captured());
        assert_eq!(model.decode_graph_replay_count(), 0);
        references.push(generated);
    }
    drop(_off);

    // Graph-enabled: same tokens for blocking decoding; cache reset keeps the
    // captured graph valid while dynamic KV/RoPE offsets advance.
    let _on = EnvGuard::set("CANDLE_VULKAN_GRAPH", "1");
    let _slots = EnvGuard::set("CANDLE_VULKAN_GRAPH_SLOTS", "2");
    for ((prompt, max_tokens), reference) in cases.iter().zip(references.iter()) {
        model.clear_kv_cache();
        let generated = run_greedy_qwen(&mut model, &device, prompt, *max_tokens, None)?;
        assert_eq!(&generated, reference, "qwen3 blocking graph mismatch");
        assert!(model.decode_graph_captured(), "graph should be captured");
        assert!(
            model.decode_graph_replay_count() >= (*max_tokens as u64).saturating_sub(1),
            "replays not recorded"
        );
    }

    // Pipelined one-token-behind readback (device-side token chaining through
    // previous slot output buffers) must also match exactly, including slot
    // wrap-around over many tokens.
    let prompt = prompt_ids(7);
    model.clear_kv_cache();
    let reference = run_greedy_qwen(&mut model, &device, &prompt, 12, None)?;
    // Reference above ran with the graph enabled; compare against a graph-off
    // run of the same prompt to stay independent of the cache state.
    let _off2 = EnvGuard::set("CANDLE_VULKAN_GRAPH", "0");
    model.clear_kv_cache();
    let reference_off = run_greedy_qwen(&mut model, &device, &prompt, 12, None)?;
    assert_eq!(reference, reference_off);
    drop(_off2);
    let _on2 = EnvGuard::set("CANDLE_VULKAN_GRAPH", "1");
    model.clear_kv_cache();
    let pipelined = run_pipelined_qwen(&mut model, &device, &prompt, 12, None)?;
    assert_eq!(pipelined, reference, "qwen3 pipelined graph mismatch");

    // EOS stop behavior: stop on the second generated token.
    let eos = reference.get(1).copied();
    let _off3 = EnvGuard::set("CANDLE_VULKAN_GRAPH", "0");
    model.clear_kv_cache();
    let eos_ref = run_greedy_qwen(&mut model, &device, &prompt, 12, eos)?;
    drop(_off3);
    let _on3 = EnvGuard::set("CANDLE_VULKAN_GRAPH", "1");
    model.clear_kv_cache();
    let eos_graph = run_pipelined_qwen(&mut model, &device, &prompt, 12, eos)?;
    assert_eq!(eos_graph, eos_ref, "qwen3 EOS graph mismatch");

    // Slot-ring change (4 slots) re-captures and wraps around correctly.
    let _slots4 = EnvGuard::set("CANDLE_VULKAN_GRAPH_SLOTS", "4");
    model.clear_kv_cache();
    let pipelined4 = run_pipelined_qwen(&mut model, &device, &prompt, 12, None)?;
    assert_eq!(
        pipelined4, reference,
        "qwen3 4-slot pipelined graph mismatch"
    );

    // Stress capture/drop lifetime: toggling the gate off drops the graph;
    // toggling it back on re-captures and reproduces the same tokens.
    let _slots2 = EnvGuard::set("CANDLE_VULKAN_GRAPH_SLOTS", "2");
    for _ in 0..2 {
        let _cycle_off = EnvGuard::set("CANDLE_VULKAN_GRAPH", "0");
        model.clear_kv_cache();
        let off = run_greedy_qwen(&mut model, &device, &prompt_ids(3), 3, None)?;
        assert!(!model.decode_graph_captured());
        drop(_cycle_off);
        let _cycle_on = EnvGuard::set("CANDLE_VULKAN_GRAPH", "1");
        model.clear_kv_cache();
        let on = run_greedy_qwen(&mut model, &device, &prompt_ids(3), 3, None)?;
        assert_eq!(on, off, "capture/drop cycle mismatch");
        assert!(model.decode_graph_captured());
    }
    Ok(())
}

#[test]
fn gemma3_graph_decode_matches_non_graph() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(path) = find_model("CANDLE_TEST_GEMMA3_GGUF", "gemma-3-4b-it-q4_0.gguf") else {
        eprintln!("skipping gemma3 graph decode test: model file not found");
        return Ok(());
    };
    let device = vulkan_device()?;
    let expect_capture = match &device {
        Device::Vulkan(vd) => vd.adapter_vendor_id() != 0x1002,
        _ => unreachable!("vulkan device"),
    };
    let mut model = load_gemma3(&path, &device)?;

    let cases: Vec<(Vec<u32>, usize)> =
        vec![(prompt_ids(1), 5), (prompt_ids(9), 6), (prompt_ids(40), 4)];

    let _off = EnvGuard::set("CANDLE_VULKAN_GRAPH", "0");
    let _slots = EnvGuard::set("CANDLE_VULKAN_GRAPH_SLOTS", "2");
    let mut references = Vec::new();
    for (prompt, max_tokens) in &cases {
        model.clear_kv_cache();
        let generated = run_greedy_gemma(&mut model, &device, prompt, *max_tokens, None)?;
        assert!(!model.decode_graph_captured());
        references.push(generated);
    }
    drop(_off);

    let _on = EnvGuard::set("CANDLE_VULKAN_GRAPH", "1");
    for ((prompt, max_tokens), reference) in cases.iter().zip(references.iter()) {
        model.clear_kv_cache();
        let generated = run_greedy_gemma(&mut model, &device, prompt, *max_tokens, None)?;
        assert_eq!(&generated, reference, "gemma3 blocking graph mismatch");
        if expect_capture {
            assert!(
                model.decode_graph_captured(),
                "gemma3 graph should be captured"
            );
            assert!(
                model.decode_graph_replay_count() >= (*max_tokens as u64).saturating_sub(1),
                "gemma3 replays not recorded"
            );
        } else {
            assert!(
                !model.decode_graph_captured(),
                "gemma3 graph is disabled on AMD Vulkan (RADV hard recovery workaround)"
            );
            assert_eq!(model.decode_graph_replay_count(), 0);
        }
    }

    let prompt = prompt_ids(5);
    model.clear_kv_cache();
    let reference_on = run_greedy_gemma(&mut model, &device, &prompt, 8, None)?;
    let _off2 = EnvGuard::set("CANDLE_VULKAN_GRAPH", "0");
    model.clear_kv_cache();
    let reference_off = run_greedy_gemma(&mut model, &device, &prompt, 8, None)?;
    assert_eq!(reference_on, reference_off);
    drop(_off2);
    let _on2 = EnvGuard::set("CANDLE_VULKAN_GRAPH", "1");
    model.clear_kv_cache();
    let pipelined = run_pipelined_gemma(&mut model, &device, &prompt, 8, None)?;
    assert_eq!(pipelined, reference_on, "gemma3 pipelined graph mismatch");

    let eos = reference_on.get(1).copied();
    let _off3 = EnvGuard::set("CANDLE_VULKAN_GRAPH", "0");
    model.clear_kv_cache();
    let eos_ref = run_greedy_gemma(&mut model, &device, &prompt, 8, eos)?;
    drop(_off3);
    let _on3 = EnvGuard::set("CANDLE_VULKAN_GRAPH", "1");
    model.clear_kv_cache();
    let eos_graph = run_pipelined_gemma(&mut model, &device, &prompt, 8, eos)?;
    assert_eq!(eos_graph, eos_ref, "gemma3 EOS graph mismatch");
    Ok(())
}
