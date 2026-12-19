//! Vulkan quantized storage: raw GGUF quantized bytes in VRAM.
//!
//! `QVulkanStorage` holds the raw quantized bytes (as read from the GGUF
//! file) in a `U8` `VulkanStorage`. Dequantization runs a per-`GgmlDType`
//! Slang kernel that reads the raw bytes and writes f32 values; the
//! matmul (`fwd`) dequantizes the weights to f32 in VRAM and runs the f32
//! GEMM; the embedding (`embedding`) dequantizes and gathers the requested
use crate::quantized::{GgmlDType, GgmlType, QStorage};
use crate::{
    backend::{BackendDevice, BackendStorage},
    CpuStorage, DType, Layout, Result, Shape, VulkanDevice, VulkanStorage,
};
use candle_vulkan_kernels::BufferView;
use candle_vulkan_kernels::{KernelName, Source};

pub struct QVulkanStorage {
    /// The raw quantized bytes (a `DType::U8` `VulkanStorage`).
    bytes: VulkanStorage,
    device: VulkanDevice,
    dtype: GgmlDType,
}

impl std::fmt::Debug for QVulkanStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QVulkanStorage")
            .field("storage_size_in_bytes", &self.storage_size_in_bytes())
            .field("dtype", &self.dtype)
            .finish()
    }
}

/// Whether the legacy DP4A Q8_0 decode kernel is explicitly requested.
/// Default is off: the fused f32 Q8_0 kernel is faster on both RADV and
/// NVIDIA (measured 2.9 us vs 79 us on R9700 and 8.3 us vs 26.8 us on
/// Blackwell for 1024x1024 decode); keep the DP4A path opt-in for tests.
pub(crate) fn q8_0_dp4a_enabled() -> bool {
    static ENABLED: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("CANDLE_VULKAN_DP4A_Q8_0").is_some());
    *ENABLED
}

/// Maps a quantized dtype to the dequantize kernel (source + name).
fn dequantize_kernel(dtype: GgmlDType) -> (Source, KernelName) {
    match dtype {
        GgmlDType::F32 => (Source::DequantF32, KernelName::DequantF32),
        GgmlDType::F16 => (Source::DequantF16, KernelName::DequantF16),
        GgmlDType::BF16 => (Source::DequantBf16, KernelName::DequantBf16),
        GgmlDType::Q4_0 => (Source::DequantQ40, KernelName::DequantQ40),
        GgmlDType::Q4_1 => (Source::DequantQ41, KernelName::DequantQ41),
        GgmlDType::Q5_0 => (Source::DequantQ50, KernelName::DequantQ50),
        GgmlDType::Q5_1 => (Source::DequantQ51, KernelName::DequantQ51),
        GgmlDType::Q8_0 => (Source::DequantQ80, KernelName::DequantQ80),
        GgmlDType::Q8_1 => (Source::DequantQ81, KernelName::DequantQ81),
        GgmlDType::Q2K => (Source::DequantQ2K, KernelName::DequantQ2K),
        GgmlDType::Q3K => (Source::DequantQ3K, KernelName::DequantQ3K),
        GgmlDType::Q4K => (Source::DequantQ4K, KernelName::DequantQ4K),
        GgmlDType::Q5K => (Source::DequantQ5K, KernelName::DequantQ5K),
        GgmlDType::Q6K => (Source::DequantQ6K, KernelName::DequantQ6K),
        GgmlDType::Q8K => (Source::DequantQ8K, KernelName::DequantQ8K),
    }
}

impl QVulkanStorage {
    /// Creates a zeroed quantized buffer holding `elem_count` elements of
    /// `dtype`.
    pub fn zeros(device: &VulkanDevice, elem_count: usize, dtype: GgmlDType) -> Result<Self> {
        let block = dtype.block_size();
        let byte_len = elem_count / block * dtype.type_size();
        let bytes = VulkanStorage::new(device, byte_len, DType::U8)?;
        // Storage is allocated uninitialized; zero it on the GPU.
        bytes.zero_fill()?;
        Ok(Self {
            bytes,
            device: device.clone(),
            dtype,
        })
    }

    /// Vulkan kernels take buffer handles; raw device pointers are not exposed.
    pub fn device_ptr(&self) -> Result<*const u8> {
        crate::bail!("vulkan: raw device pointers are not exposed by this backend")
    }

    pub fn device(&self) -> &VulkanDevice {
        &self.device
    }

    pub fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        self.bytes.buffer().as_u8().len()
    }

    /// The raw quantized bytes as a byte-view `Subbuffer`.
    fn src_bytes(&self) -> BufferView<u8> {
        self.bytes.buffer().as_u8()
    }

    pub fn data(&self) -> Result<Vec<u8>> {
        let cpu = self.bytes.to_cpu_storage()?;
        match cpu {
            CpuStorage::U8(b) => Ok(b),
            _ => crate::bail!("vulkan quantized storage is not a U8 buffer"),
        }
    }

    /// Replaces the quantized bytes with `bytes` (same dtype and size).
    pub fn set_bytes(&mut self, bytes: VulkanStorage) {
        self.bytes = bytes;
    }

    /// Quantizes the f32 values in `src` (on the Vulkan device) into this
    /// storage.
    ///
    /// Quantization only happens on the CPU for now: the f32 source is read
    /// back, quantized with the CPU path, and the quantized bytes are
    /// uploaded.
    pub fn quantize(&mut self, src: &VulkanStorage) -> Result<()> {
        let f32_data = match src.to_cpu_storage()? {
            CpuStorage::F32(b) => b,
            _ => crate::bail!("vulkan quantize: expected an f32 source"),
        };
        let elem_count = f32_data.len();
        let mut cpu_q = crate::Device::Cpu.qzeros(elem_count, self.dtype)?;
        cpu_q.quantize(&crate::Storage::Cpu(CpuStorage::F32(f32_data)))?;
        let bytes = cpu_q.data()?.into_owned();
        let bytes = self
            .device
            .storage_from_cpu_storage(&CpuStorage::U8(bytes))?;
        self.set_bytes(bytes);
        Ok(())
    }

    /// Quantizes the f32 values in `src` (on the Vulkan device) into this
    /// storage using imatrix weights.
    ///
    /// Quantization only happens on the CPU for now: the f32 source is read
    /// back, quantized with the CPU path, and the quantized bytes are
    /// uploaded.
    pub fn quantize_imatrix(
        &mut self,
        src: &VulkanStorage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        let f32_data = match src.to_cpu_storage()? {
            CpuStorage::F32(b) => b,
            _ => crate::bail!("vulkan quantize_imatrix: expected an f32 source"),
        };
        let elem_count = f32_data.len();
        let mut cpu_q = crate::Device::Cpu.qzeros(elem_count, self.dtype)?;
        cpu_q.quantize_imatrix(
            &crate::Storage::Cpu(CpuStorage::F32(f32_data)),
            imatrix_weights,
            n_per_row,
        )?;
        let bytes = cpu_q.data()?.into_owned();
        let bytes = self
            .device
            .storage_from_cpu_storage(&CpuStorage::U8(bytes))?;
        self.set_bytes(bytes);
        Ok(())
    }

    /// Quantizes the f32 values in `src` (on the CPU) into this storage
    /// using imatrix weights.
    ///
    /// Quantization only happens on the CPU for now.
    pub fn quantize_imatrix_onto(
        &mut self,
        src: &CpuStorage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        let elem_count = src.as_slice::<f32>()?.len();
        let mut cpu_q = crate::Device::Cpu.qzeros(elem_count, self.dtype)?;

        if let QStorage::Cpu(storage) = &mut cpu_q {
            storage.from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row);
        } else {
            unreachable!()
        }

        let bytes = cpu_q.data()?.into_owned();
        let bytes = self
            .device
            .storage_from_cpu_storage(&CpuStorage::U8(bytes))?;
        self.set_bytes(bytes);
        Ok(())
    }

    /// Quantizes the f32 values in `src` (on the CPU) into this storage.
    ///
    /// Quantization only happens on the CPU for now.
    pub fn quantize_onto(&mut self, src: &CpuStorage) -> Result<()> {
        let elem_count = src.as_slice::<f32>()?.len();
        let mut cpu_q = crate::Device::Cpu.qzeros(elem_count, self.dtype)?;

        if let QStorage::Cpu(storage) = &mut cpu_q {
            storage.from_float(src.as_slice::<f32>()?);
        } else {
            unreachable!()
        }

        let bytes = cpu_q.data()?.into_owned();
        let bytes = self
            .device
            .storage_from_cpu_storage(&CpuStorage::U8(bytes))?;
        self.set_bytes(bytes);
        Ok(())
    }

    /// Dequantizes `elem_count` elements to an f32 `VulkanStorage`.
    pub fn dequantize(&self, elem_count: usize) -> Result<VulkanStorage> {
        let block = self.dtype.block_size();
        if !elem_count.is_multiple_of(block) {
            crate::bail!(
                "dequantize: elem_count {elem_count} is not a multiple of block size {block}"
            );
        }
        self.dequantize_src(self.src_bytes(), 0, elem_count)
    }

    /// Dequantizes `elem_count` elements starting at byte offset `src_offset`
    /// of `src` (a byte-view of the quantized data holding at least
    /// `src_offset + (elem_count / block)` blocks) to an f32 `VulkanStorage`.
    /// `elem_count` must be a multiple of the block size. The offset is passed
    /// to the shader rather than as a descriptor-buffer offset so that the
    /// descriptor offset stays a multiple of the storage-buffer offset
    /// alignment (the per-row byte stride of e.g. Q3K is 110 bytes, which is
    /// not 4-byte aligned).
    fn dequantize_src(
        &self,
        src: BufferView<u8>,
        src_offset: u64,
        elem_count: usize,
    ) -> Result<VulkanStorage> {
        let num_blocks = elem_count / self.dtype.block_size();
        let (source, name) = dequantize_kernel(self.dtype);
        let out = VulkanStorage::new(&self.device, elem_count, DType::F32)?;
        let dst = match out.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::F32(b) => b.clone(),
            _ => crate::bail!("dequantize: out was created as F32"),
        };
        let params = candle_vulkan_kernels::push_constants::DequantParams {
            num_blocks: num_blocks as u64,
            src_offset,
        };
        let kernels = self.device.kernels();
        self.device.execute(move |cbb| {
            candle_vulkan_kernels::call_dequantize_slang(
                cbb, &kernels, source, name, &src, &dst, &params, elem_count,
            )
            .map_err(|e| e.to_string())
        })?;
        // No pipeline sync: consumers either enqueue further work on the
        // same queue (ordered after this kernel) or read back, which syncs.
        Ok(out)
    }

    /// Gathers the requested embedding rows.
    ///
    /// A single id (decode) dequantizes only the requested row: each row is a
    /// contiguous range of quantized blocks, so the per-type dequantize kernel
    /// runs over the whole source buffer at the row's byte offset (`hidden /
    /// block` blocks) instead of the whole `(rows, hidden)` matrix. Multiple
    /// ids (prefill) dequantize the whole matrix to f32 and gather along dim 0.
    pub fn embedding(
        &self,
        rows: usize,
        hidden: usize,
        ids_storage: &VulkanStorage,
        _ids_l: &Layout,
    ) -> Result<VulkanStorage> {
        if !hidden.is_multiple_of(self.dtype.block_size()) {
            crate::bail!(
                "quantized embedding hidden size {hidden} is not divisible by block size {}",
                self.dtype.block_size()
            )
        }
        let ids_cpu = ids_storage.to_cpu_storage()?;
        let ids_vals: Vec<u32> = match ids_cpu {
            CpuStorage::U32(v) => v,
            _ => crate::bail!("quantized embedding: ids must be u32"),
        };
        // Decode fast path: dequantize the single requested row.
        if ids_vals.len() == 1 {
            let id = ids_vals[0] as usize;
            if id >= rows {
                crate::bail!("quantized embedding: id {id} out of range [0, {rows})");
            }
            let block = self.dtype.block_size();
            let row_bytes = (hidden / block) * self.dtype.type_size();
            let start = id as u64 * row_bytes as u64;
            return self.dequantize_src(self.src_bytes(), start, hidden);
        }
        let num_ids = ids_vals.len();
        let data_f32 = self.dequantize(rows * hidden)?;
        let data_l = Layout::new((rows, hidden).into(), vec![hidden, 1], 0);
        // The Vulkan gather does per-element row selection (output shape = ids
        // shape), so build 2D ids `(num_ids, hidden)` with each row the id
        // repeated to gather full rows: `out[i][j] = data[ids[i]][j]`.
        let ids2d: Vec<u32> = ids_vals
            .iter()
            .flat_map(|&id| std::iter::repeat_n(id, hidden))
            .collect();
        let ids2d_storage = self
            .device
            .storage_from_cpu_storage(&CpuStorage::U32(ids2d))?;
        let ids2d_l = Layout::new((num_ids, hidden).into(), vec![hidden, 1], 0);
        let out = data_f32.gather(&data_l, &ids2d_storage, &ids2d_l, 0)?;
        Ok(out)
    }

    /// Quantized matmul: dequantizes the `(n, k)` weights to f32 and runs the
    /// f32 GEMM with the `(b, m, k)` lhs. Single-row inputs (decode) with
    /// Q4_0 or Q4_K weights use the fused dequant+GEMM kernel instead, which
    /// keeps the weights quantized in VRAM (no f32 materialization); larger
    /// inputs materialize the weights because the fused kernel dequantizes
    /// once per output row.
    pub fn fwd(
        &self,
        self_shape: &Shape,
        storage: &VulkanStorage,
        layout: &Layout,
    ) -> Result<(VulkanStorage, Shape)> {
        let (n, k) = self_shape.dims2()?;
        let dims = layout.shape().dims().to_vec();
        let (b, m) = match dims.len() {
            2 => (1usize, dims[0]),
            3 => (dims[0], dims[1]),
            _ => crate::bail!("quantized matmul: unsupported input rank {}", dims.len()),
        };
        let k2 = *dims.last().ok_or_else(|| {
            crate::Error::Vulkan("quantized matmul: empty dims".to_string().into())
        })?;
        if k2 != k {
            crate::bail!("mismatch on matmul dim {self_shape:?} {layout:?}");
        }
        let m_total = b * m;
        let orig = storage.dtype();
        let lhs = if orig == DType::F32 {
            storage.clone()
        } else {
            storage.to_dtype(layout, DType::F32)?
        };
        let lhs_offset = if orig == DType::F32 {
            layout.start_offset()
        } else {
            0
        };
        // Fused dequant+GEMM: single-row lhs (decode) uses the per-column
        // decode kernels, multi-row lhs (prefill) the per-element prefill
        // kernels, for the quantization formats they support.
        let fused = match (self.dtype, m_total == 1) {
            (GgmlDType::Q4_0, true) if k.is_multiple_of(32) => {
                Some((Source::FusedQ40Gemm, KernelName::FusedQ40GemmF32))
            }
            (GgmlDType::Q4_0, false) if k.is_multiple_of(32) => {
                Some((Source::FusedQ40GemmM, KernelName::FusedQ40GemmMF32))
            }
            (GgmlDType::Q4K, true) if k.is_multiple_of(256) => {
                Some((Source::FusedQ4kGemm, KernelName::FusedQ4kGemmF32))
            }
            (GgmlDType::Q4K, false) if k.is_multiple_of(256) => {
                Some((Source::FusedQ4kGemmM, KernelName::FusedQ4kGemmMF32))
            }
            (GgmlDType::Q5_0, true) if k.is_multiple_of(32) => {
                Some((Source::FusedQ50Gemm, KernelName::FusedQ50GemmF32))
            }
            (GgmlDType::Q5_1, true) if k.is_multiple_of(32) => {
                Some((Source::FusedQ51Gemm, KernelName::FusedQ51GemmF32))
            }
            (GgmlDType::Q8_0, true) if k.is_multiple_of(32) => {
                Some((Source::FusedQ80Gemm, KernelName::FusedQ80GemmF32))
            }
            (GgmlDType::Q8_1, true) if k.is_multiple_of(32) => {
                Some((Source::FusedQ81Gemm, KernelName::FusedQ81GemmF32))
            }
            (GgmlDType::Q5K, true) if k.is_multiple_of(256) => {
                Some((Source::FusedQ5kGemm, KernelName::FusedQ5kGemmF32))
            }
            (GgmlDType::Q8K, true) if k.is_multiple_of(256) => {
                Some((Source::FusedQ8kGemm, KernelName::FusedQ8kGemmF32))
            }
            (GgmlDType::Q5K, false) if k.is_multiple_of(256) => {
                Some((Source::FusedQ5kGemmM, KernelName::FusedQ5kGemmMF32))
            }
            (GgmlDType::Q6K, true) if k.is_multiple_of(256) => {
                Some((Source::FusedQ6kGemm, KernelName::FusedQ6kGemmF32))
            }
            (GgmlDType::Q6K, false) if k.is_multiple_of(256) => {
                Some((Source::FusedQ6kGemmM, KernelName::FusedQ6kGemmMF32))
            }
            (GgmlDType::Q8K, false) if k.is_multiple_of(256) => {
                Some((Source::FusedQ8kGemmM, KernelName::FusedQ8kGemmMF32))
            }
            _ => None,
        };
        // Legacy DP4A Q8_0 decode path is opt-in (off by default): the exact
        // fused f32 Q8_0 kernel is substantially faster on both RADV and
        // NVIDIA for single-row decode.
        let dp4a_q8_0 = q8_0_dp4a_enabled()
            && self.dtype == GgmlDType::Q8_0
            && m_total == 1
            && k.is_multiple_of(32)
            && self.device.supports_dp4a();
        let quant_coopmat = match self.dtype {
            GgmlDType::Q4_0 | GgmlDType::Q8_0 => k.is_multiple_of(32),
            // Q4_1's min term and Q5_0's high-bit decode lose to the
            // fused kernel on large matrices.
            GgmlDType::Q4_1 | GgmlDType::Q5_0 => {
                k.is_multiple_of(32) && m_total * n * k <= 1_500_000_000
            }
            GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K => k.is_multiple_of(256),
            _ => false,
        } && m_total > 1
            && n.is_multiple_of(16)
            && self.device.coopmat_block_loads()
            && self.device.coopmat_conversions()
            // The block-load path decodes weights to f16 and converts the
            // activations to f16; keep the f32/bf16 fused paths for their
            // higher-precision inputs.
            && orig == DType::F16;
        let out = if quant_coopmat {
            let (lhs_f16, lhs_f16_offset) = if orig == DType::F16 {
                (storage.clone(), layout.start_offset())
            } else {
                let lhs_l = Layout::new((m_total, k).into(), vec![k, 1], lhs_offset);
                (lhs.to_dtype(&lhs_l, DType::F16)?, 0)
            };
            let (source, name) = match self.dtype {
                GgmlDType::Q4_0 => (Source::GemmQ4_0CoopMat, KernelName::GemmQ4_0CoopMat),
                GgmlDType::Q4_1 => (Source::GemmQ4_1CoopMat, KernelName::GemmQ4_1CoopMat),
                GgmlDType::Q5_0 => (Source::GemmQ5_0CoopMat, KernelName::GemmQ5_0CoopMat),
                GgmlDType::Q8_0 => (Source::GemmQ8_0CoopMat, KernelName::GemmQ8_0CoopMat),
                GgmlDType::Q4K => (Source::GemmQ4kCoopMat, KernelName::GemmQ4kCoopMat),
                GgmlDType::Q5K => (Source::GemmQ5kCoopMat, KernelName::GemmQ5kCoopMat),
                GgmlDType::Q6K => (Source::GemmQ6kCoopMat, KernelName::GemmQ6kCoopMat),
                _ => unreachable!("quant coopmat dtype checked above"),
            };
            self.fused_quant_coopmat_gemm(&lhs_f16, lhs_f16_offset, m_total, n, k, source, name)?
        } else if dp4a_q8_0 {
            self.fused_q8_0_gemm_dp4a(&lhs, lhs_offset, n, k)?
        } else {
            match fused {
                Some((source, name)) => {
                    self.fused_quant_gemm(&lhs, lhs_offset, m_total, n, k, source, name)?
                }
                None => {
                    let data_f32 = self.dequantize(n * k)?;
                    // The weight is (n, k) contiguous; view it as the (k, n) rhs (transposed).
                    let rhs_l = Layout::new((k, n).into(), vec![1, k], 0);
                    let lhs_l = Layout::new((m_total, k).into(), vec![k, 1], lhs_offset);
                    lhs.matmul(&data_f32, (1, m_total, n, k), &lhs_l, &rhs_l)?
                }
            }
        };
        let out = if orig == DType::F32 {
            out
        } else {
            let out_l = Layout::new((m_total, n).into(), vec![n, 1], 0);
            out.to_dtype(&out_l, orig)?
        };
        let mut out_shape = dims;
        out_shape.pop();
        out_shape.push(n);
        Ok((out, out_shape.into()))
    }

    /// Fused dequant+matmul: `out[m, n] = lhs[m, k] @ dequant(W[n, k])`
    /// with the weights dequantized in the kernel (no f32
    /// materialization). `m == 1` selects the decode kernels, `m > 1` the
    /// prefill kernels.
    #[allow(clippy::too_many_arguments)]
    fn fused_quant_gemm(
        &self,
        lhs: &VulkanStorage,
        lhs_offset: usize,
        m: usize,
        n: usize,
        k: usize,
        source: Source,
        name: KernelName,
    ) -> Result<VulkanStorage> {
        let lhs_buf = match lhs.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::F32(b) => b
                .clone()
                .slice(lhs_offset as u64..(lhs_offset + m * k) as u64),
            _ => crate::bail!("fused quant gemm: lhs must be f32"),
        };
        let out = VulkanStorage::new(&self.device, m * n, DType::F32)?;
        let dst = match out.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::F32(b) => b.clone(),
            _ => crate::bail!("fused quant gemm: out was created as F32"),
        };
        let src = self.src_bytes();
        let params = candle_vulkan_kernels::push_constants::FusedQuantGemmParams {
            m: m as u64,
            n: n as u64,
            k: k as u64,
        };
        let kernels = self.device.kernels();
        // The fused Q6_K dispatches must run in their own command buffer:
        // on the R9700 (radv), a buffer transfer recorded in the same or a
        // following command buffer after these dispatches misreads buffers
        // written by the batch (stale readback contents, or a hard-recovery
        // device loss) — the same class of ordering bug
        // `Kernels::prime_coopmat_output` works around for
        // cooperative-matrix dispatches. Draining before and after keeps
        // every Q6_K dispatch isolated from buffer transfers.
        let isolated = matches!(
            name,
            candle_vulkan_kernels::KernelName::FusedQ6kGemmF32
                | candle_vulkan_kernels::KernelName::FusedQ6kGemmMF32
        );
        if isolated {
            self.device.capture_barrier_or_synchronize()?;
        }
        self.device.execute(move |cbb| {
            candle_vulkan_kernels::call_fused_quant_gemm_slang(
                cbb, &kernels, source, name, &lhs_buf, &src, &dst, &params, m, n,
            )
            .map_err(|e| e.to_string())
        })?;
        if isolated {
            self.device.capture_barrier_or_synchronize()?;
        }
        Ok(out)
    }

    /// Fused quantized lm_head + greedy argmax for a single-row lhs:
    /// computes `argmax(lhs @ dequant(W[n, k])^T)` over the `n` output
    /// columns without materializing the full logits vector. The decode
    /// GEMM writes one `(max, index)` partial per 32-column workgroup and a
    /// one-workgroup reduction picks the winning index (tie-breaking and
    /// NaN handling match the Vulkan `reduce_ops.slang` argmax kernel).
    /// Returns `Ok(None)` for dtypes/shapes without a fused argmax kernel so
    /// the caller falls back to the logits-returning path.
    pub fn fused_argmax_gemm(
        &self,
        lhs: &VulkanStorage,
        lhs_offset: usize,
        n: usize,
        k: usize,
    ) -> Result<Option<VulkanStorage>> {
        if n == 0 || k == 0 {
            return Ok(None);
        }
        let dp4a_q8_0 = q8_0_dp4a_enabled()
            && self.dtype == GgmlDType::Q8_0
            && k.is_multiple_of(32)
            && self.device.supports_dp4a();
        let (source, name) = if dp4a_q8_0 {
            (
                Source::FusedQ80GemmDp4aArgmax,
                KernelName::FusedQ80GemmDp4aArgmaxF32,
            )
        } else {
            match (self.dtype, k) {
                (GgmlDType::Q4_0, k) if k.is_multiple_of(32) => (
                    Source::FusedQ40GemmArgmax,
                    KernelName::FusedQ40GemmArgmaxF32,
                ),
                (GgmlDType::Q4K, k) if k.is_multiple_of(256) => (
                    Source::FusedQ4kGemmArgmax,
                    KernelName::FusedQ4kGemmArgmaxF32,
                ),
                (GgmlDType::Q5_0, k) if k.is_multiple_of(32) => (
                    Source::FusedQ50GemmArgmax,
                    KernelName::FusedQ50GemmArgmaxF32,
                ),
                (GgmlDType::Q5_1, k) if k.is_multiple_of(32) => (
                    Source::FusedQ51GemmArgmax,
                    KernelName::FusedQ51GemmArgmaxF32,
                ),
                (GgmlDType::Q8_0, k) if k.is_multiple_of(32) => (
                    Source::FusedQ80GemmArgmax,
                    KernelName::FusedQ80GemmArgmaxF32,
                ),
                (GgmlDType::Q8_1, k) if k.is_multiple_of(32) => (
                    Source::FusedQ81GemmArgmax,
                    KernelName::FusedQ81GemmArgmaxF32,
                ),
                (GgmlDType::Q5K, k) if k.is_multiple_of(256) => (
                    Source::FusedQ5kGemmArgmax,
                    KernelName::FusedQ5kGemmArgmaxF32,
                ),
                (GgmlDType::Q6K, k) if k.is_multiple_of(256) => (
                    Source::FusedQ6kGemmArgmax,
                    KernelName::FusedQ6kGemmArgmaxF32,
                ),
                (GgmlDType::Q8K, k) if k.is_multiple_of(256) => (
                    Source::FusedQ8kGemmArgmax,
                    KernelName::FusedQ8kGemmArgmaxF32,
                ),
                _ => return Ok(None),
            }
        };
        let lhs_buf = match lhs.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::F32(b) => {
                b.clone().slice(lhs_offset as u64..(lhs_offset + k) as u64)
            }
            _ => crate::bail!("fused argmax gemm: lhs must be f32"),
        };
        let n_groups = n.div_ceil(32);
        let partial_val = VulkanStorage::new(&self.device, n_groups, DType::F32)?;
        let partial_idx = VulkanStorage::new(&self.device, n_groups, DType::U32)?;
        let out = VulkanStorage::new(&self.device, 1, DType::U32)?;
        let pval_buf = match partial_val.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::F32(b) => b.clone(),
            _ => crate::bail!("fused argmax gemm: partial val was created as F32"),
        };
        let pidx_buf = match partial_idx.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::U32(b) => b.clone(),
            _ => crate::bail!("fused argmax gemm: partial idx was created as U32"),
        };
        let out_buf = match out.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::U32(b) => b.clone(),
            _ => crate::bail!("fused argmax gemm: out was created as U32"),
        };
        let src = self.src_bytes();
        let gparams = candle_vulkan_kernels::push_constants::FusedQuantGemmParams {
            m: 1,
            n: n as u64,
            k: k as u64,
        };
        let rparams = candle_vulkan_kernels::ArgmaxReduceParams { n: n_groups as u64 };
        let kernels = self.device.kernels();
        if dp4a_q8_0 {
            let lhsq = VulkanStorage::new(&self.device, k, DType::U8)?;
            let lhsq_buf = match lhsq.buffer() {
                crate::vulkan_backend::VulkanStorageBuffer::U8(b) => b.clone(),
                _ => crate::bail!("fused argmax gemm: lhsq was created as U8"),
            };
            let scale = VulkanStorage::new(&self.device, 1, DType::F32)?;
            let scale_buf = match scale.buffer() {
                crate::vulkan_backend::VulkanStorageBuffer::F32(b) => b.clone(),
                _ => crate::bail!("fused argmax gemm: scale was created as F32"),
            };
            let qparams = candle_vulkan_kernels::UnaryParams {
                count: k as u64,
                extra: 0.0,
            };
            self.device.execute(move |cbb| {
                candle_vulkan_kernels::call_quantize_lhs_i8(
                    cbb, &kernels, &lhs_buf, &lhsq_buf, &scale_buf, &qparams,
                )
                .map_err(|e| e.to_string())?;
                candle_vulkan_kernels::call_fused_q8_0_gemm_dp4a_argmax(
                    cbb, &kernels, &lhsq_buf, &src, &scale_buf, &pval_buf, &pidx_buf, &gparams, n,
                )
                .map_err(|e| e.to_string())?;
                candle_vulkan_kernels::call_argmax_reduce_slang(
                    cbb, &kernels, &pval_buf, &pidx_buf, &out_buf, &rparams,
                )
                .map_err(|e| e.to_string())
            })?;
        } else if matches!(name, KernelName::FusedQ6kGemmArgmaxF32) {
            // Same RADV ordering workaround as `fused_quant_gemm`: the Q6_K
            // dispatch must run in its own command buffer, isolated from
            // buffer transfers. Keep the argmax reduction in a separate
            // pending batch afterwards (merged with the id readback copy) so
            // the GPU still overlaps it with the CPU recording the next
            // token, matching the unfused logits + argmax schedule.
            self.device.capture_barrier_or_synchronize()?;
            let lhs_p = lhs_buf.clone();
            let src_p = src.clone();
            let pval_p = pval_buf.clone();
            let pidx_p = pidx_buf.clone();
            let kernels_p = kernels.clone();
            self.device.execute(move |cbb| {
                candle_vulkan_kernels::call_fused_quant_gemm_argmax_slang(
                    cbb, &kernels_p, source, name, &lhs_p, &src_p, &pval_p, &pidx_p, &gparams, n,
                )
                .map_err(|e| e.to_string())
            })?;
            self.device.capture_barrier_or_synchronize()?;
            self.device.execute(move |cbb| {
                candle_vulkan_kernels::call_argmax_reduce_slang(
                    cbb, &kernels, &pval_buf, &pidx_buf, &out_buf, &rparams,
                )
                .map_err(|e| e.to_string())
            })?;
        } else {
            self.device.execute(move |cbb| {
                candle_vulkan_kernels::call_fused_quant_gemm_argmax_slang(
                    cbb, &kernels, source, name, &lhs_buf, &src, &pval_buf, &pidx_buf, &gparams, n,
                )
                .map_err(|e| e.to_string())?;
                candle_vulkan_kernels::call_argmax_reduce_slang(
                    cbb, &kernels, &pval_buf, &pidx_buf, &out_buf, &rparams,
                )
                .map_err(|e| e.to_string())
            })?;
        }
        Ok(Some(out))
    }

    /// Fused gate/up dequant+GEMM with a SiLU*mul epilogue for a single-row
    /// (decode) lhs: the weight holds the concatenated `(2 * n_out, k)` gate
    /// and up rows, and the output is `silu(lhs @ gate^T) * (lhs @ up^T)`
    /// of `n_out` elements. Returns `Ok(None)` for weight dtypes whose decode
    /// kernel has no gate/up variant so the caller falls back to the unfused
    /// path.
    pub fn fused_gate_up_silu_gemm(
        &self,
        lhs: &VulkanStorage,
        lhs_offset: usize,
        n_out: usize,
        k: usize,
    ) -> Result<Option<VulkanStorage>> {
        let (source, name) = match (self.dtype, k) {
            (GgmlDType::Q4_0, k) if k.is_multiple_of(32) => {
                (Source::FusedQ40Gemm, KernelName::FusedQ40GemmGateUpF32)
            }
            (GgmlDType::Q4K, k) if k.is_multiple_of(256) => {
                (Source::FusedQ4kGemm, KernelName::FusedQ4kGemmGateUpF32)
            }
            (GgmlDType::Q5_0, k) if k.is_multiple_of(32) => {
                (Source::FusedQ50Gemm, KernelName::FusedQ50GemmGateUpF32)
            }
            (GgmlDType::Q5_1, k) if k.is_multiple_of(32) => {
                (Source::FusedQ51Gemm, KernelName::FusedQ51GemmGateUpF32)
            }
            (GgmlDType::Q8_0, k) if k.is_multiple_of(32) => {
                (Source::FusedQ80Gemm, KernelName::FusedQ80GemmGateUpF32)
            }
            (GgmlDType::Q8_1, k) if k.is_multiple_of(32) => {
                (Source::FusedQ81Gemm, KernelName::FusedQ81GemmGateUpF32)
            }
            (GgmlDType::Q5K, k) if k.is_multiple_of(256) => {
                (Source::FusedQ5kGemm, KernelName::FusedQ5kGemmGateUpF32)
            }
            (GgmlDType::Q6K, k) if k.is_multiple_of(256) => {
                (Source::FusedQ6kGemm, KernelName::FusedQ6kGemmGateUpF32)
            }
            (GgmlDType::Q8K, k) if k.is_multiple_of(256) => {
                (Source::FusedQ8kGemm, KernelName::FusedQ8kGemmGateUpF32)
            }
            _ => return Ok(None),
        };
        let lhs_buf = match lhs.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::F32(b) => {
                b.clone().slice(lhs_offset as u64..(lhs_offset + k) as u64)
            }
            _ => crate::bail!("fused gate-up gemm: lhs must be f32"),
        };
        let out = VulkanStorage::new(&self.device, n_out, DType::F32)?;
        let dst = match out.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::F32(b) => b.clone(),
            _ => crate::bail!("fused gate-up gemm: out was created as F32"),
        };
        let src = self.src_bytes();
        let params = candle_vulkan_kernels::push_constants::FusedQuantGemmParams {
            m: 1,
            n: n_out as u64,
            k: k as u64,
        };
        let kernels = self.device.kernels();
        // Isolate the Q6_K gate/up dispatch for the same RADV ordering bug as
        // `fused_quant_gemm`.
        let isolated = matches!(name, KernelName::FusedQ6kGemmGateUpF32);
        if isolated {
            self.device.capture_barrier_or_synchronize()?;
        }
        self.device.execute(move |cbb| {
            candle_vulkan_kernels::call_fused_quant_gemm_slang(
                cbb, &kernels, source, name, &lhs_buf, &src, &dst, &params, 1, n_out,
            )
            .map_err(|e| e.to_string())
        })?;
        if isolated {
            self.device.capture_barrier_or_synchronize()?;
        }
        Ok(Some(out))
    }

    /// Quantized prefill GEMM using VK_NV_cooperative_matrix2 block loads:
    /// the raw Q4_0/Q4_1/Q5_0/Q8_0/Q4K/Q5K/Q6K blocks are decoded
    /// in-register by the cooperative-matrix load, so the weights are never
    /// materialized as f16/f32. The output is allocated with rows padded to
    /// a multiple of 16 (the cooperative-matrix tile height) and truncated
    /// to the logical `m * n` elements after the dispatch.
    #[allow(clippy::too_many_arguments)]
    fn fused_quant_coopmat_gemm(
        &self,
        lhs: &VulkanStorage,
        lhs_offset: usize,
        m: usize,
        n: usize,
        k: usize,
        source: Source,
        name: KernelName,
    ) -> Result<VulkanStorage> {
        let lhs_buf = match lhs.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::F16(b) => b
                .clone()
                .slice(lhs_offset as u64..(lhs_offset + m * k) as u64),
            _ => crate::bail!("quant coopmat gemm: lhs must be f16"),
        };
        let m_pad = m.div_ceil(16) * 16;
        let out = VulkanStorage::new(&self.device, m_pad * n, DType::F16)?;
        let dst = match out.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::F16(b) => b.clone(),
            _ => crate::bail!("quant coopmat gemm: out was created as F16"),
        };
        let src = self.src_bytes();
        let params = candle_vulkan_kernels::push_constants::GemmParams {
            batch: 1,
            m: m as u64,
            n: n as u64,
            k: k as u64,
            rhs_transposed: 0,
            sk: k as u64,
            sn: n as u64,
        };
        let kernels = self.device.kernels();
        let tile_cols = self.device.coopmat_tiles_per_workgroup();
        self.device.execute(move |cbb| {
            candle_vulkan_kernels::call_gemm_quant_coopmat(
                cbb, &kernels, source, name, &lhs_buf, &src, &dst, &params, 1, m, n, tile_cols,
            )
            .map_err(|e| e.to_string())
        })?;
        Ok(out.truncated(m * n))
    }

    /// DP4A Q8_0 decode GEMM: quantizes the single-row f32 lhs to i8
    /// (`quantize_lhs_i8`), then computes `out[n] = lhsq[k] . dequant(Q8_0
    /// W[n, k])` with the integer-dot kernel. The lhs i8 rounding is the
    /// only extra error source vs the exact f32 fused kernel.
    fn fused_q8_0_gemm_dp4a(
        &self,
        lhs: &VulkanStorage,
        lhs_offset: usize,
        n: usize,
        k: usize,
    ) -> Result<VulkanStorage> {
        let lhs_buf = match lhs.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::F32(b) => {
                b.clone().slice(lhs_offset as u64..(lhs_offset + k) as u64)
            }
            _ => crate::bail!("dp4a q8_0 gemm: lhs must be f32"),
        };
        let lhsq = VulkanStorage::new(&self.device, k, DType::U8)?;
        let lhsq_buf = match lhsq.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::U8(b) => b.clone(),
            _ => crate::bail!("dp4a q8_0 gemm: lhsq was created as U8"),
        };
        let scale = VulkanStorage::new(&self.device, 1, DType::F32)?;
        let scale_buf = match scale.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::F32(b) => b.clone(),
            _ => crate::bail!("dp4a q8_0 gemm: scale was created as F32"),
        };
        let out = VulkanStorage::new(&self.device, n, DType::F32)?;
        let dst = match out.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::F32(b) => b.clone(),
            _ => crate::bail!("dp4a q8_0 gemm: out was created as F32"),
        };
        let src = self.src_bytes();
        let qparams = candle_vulkan_kernels::UnaryParams {
            count: k as u64,
            extra: 0.0,
        };
        let gparams = candle_vulkan_kernels::push_constants::FusedQuantGemmParams {
            m: 1,
            n: n as u64,
            k: k as u64,
        };
        let kernels = self.device.kernels();
        self.device.execute(move |cbb| {
            candle_vulkan_kernels::call_quantize_lhs_i8(
                cbb, &kernels, &lhs_buf, &lhsq_buf, &scale_buf, &qparams,
            )
            .map_err(|e| e.to_string())?;
            candle_vulkan_kernels::call_fused_q8_0_gemm_dp4a(
                cbb, &kernels, &lhsq_buf, &src, &scale_buf, &dst, &gparams, n,
            )
            .map_err(|e| e.to_string())
        })?;
        Ok(out)
    }

    /// Fused routed-MoE quantized GEMM:
    /// `out[route, n] = lhs[route, k] @ dequant(W[ids[route], n, k])`.
    ///
    /// `lhs` is the `(num_routes, k)` f32 per-route activations, `ids` the
    /// `(num_routes,)` u32 selected expert ids, and the weight is the
    /// `(experts, n, k)` quantized storage. The dequantization happens on
    /// the fly in the kernel (no f32 materialization of the expert
    /// weights). The result is the `(num_routes, n)` f32 matrix.
    pub fn fused_moe_gemm(
        &self,
        lhs: &VulkanStorage,
        ids: &VulkanStorage,
        experts: usize,
        n: usize,
        k: usize,
        num_routes: usize,
    ) -> Result<VulkanStorage> {
        let (source, name) = match self.dtype {
            GgmlDType::Q2K => (Source::FusedQ2kMoeGemm, KernelName::FusedQ2kMoeGemmF32),
            GgmlDType::Q3K => (Source::FusedQ3kMoeGemm, KernelName::FusedQ3kMoeGemmF32),
            GgmlDType::Q4K => (Source::FusedQ4kMoeGemm, KernelName::FusedQ4kMoeGemmF32),
            GgmlDType::Q6K => (Source::FusedQ6kMoeGemm, KernelName::FusedQ6kMoeGemmF32),
            GgmlDType::Q8_0 => (Source::FusedQ80MoeGemm, KernelName::FusedQ80MoeGemmF32),
            _ => crate::bail!("fused moe gemm: dtype {:?} not supported", self.dtype),
        };
        let lhs_buf = match lhs.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::F32(b) => b.clone(),
            _ => crate::bail!("fused moe gemm: lhs must be f32"),
        };
        let ids_buf = match ids.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::U32(b) => b.clone(),
            _ => crate::bail!("fused moe gemm: ids must be u32"),
        };
        let out = VulkanStorage::new(&self.device, num_routes * n, DType::F32)?;
        let dst = match out.buffer() {
            crate::vulkan_backend::VulkanStorageBuffer::F32(b) => b.clone(),
            _ => crate::bail!("fused moe gemm: out was created as F32"),
        };
        let src = self.src_bytes();
        let weight_expert_bytes = self.storage_size_in_bytes() / experts;
        let params = candle_vulkan_kernels::push_constants::FusedMoeGemmParams {
            n: n as u64,
            k: k as u64,
            weight_expert_bytes: weight_expert_bytes as u64,
        };
        let kernels = self.device.kernels();
        // The fused Q6_K dispatches must run in their own command buffer
        // (the same radv ordering bug `fused_quant_gemm` works around).
        let isolated = matches!(name, KernelName::FusedQ6kMoeGemmF32);
        if isolated {
            self.device.capture_barrier_or_synchronize()?;
        }
        self.device.execute(move |cbb| {
            candle_vulkan_kernels::call_fused_moe_gemm_slang(
                cbb, &kernels, source, name, &lhs_buf, &dst, &src, &ids_buf, &params, n, num_routes,
            )
            .map_err(|e| e.to_string())
        })?;
        if isolated {
            self.device.capture_barrier_or_synchronize()?;
        }
        Ok(out)
    }
}

/// Uploads raw quantized bytes to the Vulkan device.
pub fn load_quantized<T: GgmlType + Send + Sync + 'static>(
    device: &VulkanDevice,
    data: &[T],
) -> Result<super::QStorage> {
    let dtype = T::DTYPE;
    let raw = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    let bytes = device.storage_from_cpu_storage(&CpuStorage::U8(raw.to_vec()))?;
    Ok(super::QStorage::Vulkan(Box::new(QVulkanStorage {
        bytes,
        device: device.clone(),
        dtype,
    })))
}
