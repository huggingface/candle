use candle_core::{safetensors::load_buffer, DType, Device, Tensor};
use safetensors::View;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, Ordering};

const CAP: usize = 1024;

#[derive(Clone, Copy)]
struct Entry {
    ptr: usize,
    layout: Layout,
}

impl Entry {
    const EMPTY: Self = Self {
        ptr: 0,
        layout: Layout::new::<u8>(),
    };
}

struct AllocTable {
    active: bool,
    entries: [Entry; CAP],
    mismatch: Option<(Layout, Layout)>,
    overflow: bool,
}

impl AllocTable {
    const fn new() -> Self {
        Self {
            active: false,
            entries: [Entry::EMPTY; CAP],
            mismatch: None,
            overflow: false,
        }
    }

    fn insert(&mut self, ptr: usize, layout: Layout) {
        if let Some(slot) = self.entries.iter_mut().find(|e| e.ptr == 0 || e.ptr == ptr) {
            *slot = Entry { ptr, layout };
        } else {
            self.overflow = true;
        }
    }

    fn remove(&mut self, ptr: usize, layout: Layout) -> Option<Layout> {
        let entry = self.entries.iter_mut().find(|e| e.ptr == ptr)?;
        let recorded = entry.layout;
        if recorded != layout && self.mismatch.is_none() {
            self.mismatch = Some((recorded, layout));
        }
        *entry = Entry::EMPTY;
        Some(recorded)
    }
}

struct CheckedAlloc {
    lock: AtomicBool,
    table: UnsafeCell<AllocTable>,
}

unsafe impl Sync for CheckedAlloc {}

impl CheckedAlloc {
    const fn new() -> Self {
        Self {
            lock: AtomicBool::new(false),
            table: UnsafeCell::new(AllocTable::new()),
        }
    }

    fn with_table<R>(&self, f: impl FnOnce(&mut AllocTable) -> R) -> R {
        while self
            .lock
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::hint::spin_loop();
        }
        let res = unsafe { f(&mut *self.table.get()) };
        self.lock.store(false, Ordering::Release);
        res
    }
}

#[global_allocator]
static ALLOC: CheckedAlloc = CheckedAlloc::new();

unsafe impl GlobalAlloc for CheckedAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            self.with_table(|t| {
                if t.active {
                    t.insert(ptr as usize, layout);
                }
            });
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let recorded = self.with_table(|t| t.remove(ptr as usize, layout));
        unsafe { System.dealloc(ptr, recorded.unwrap_or(layout)) };
    }
}

fn assert_matching_dealloc_layout(label: &str, f: impl FnOnce()) {
    ALLOC.with_table(|t| {
        t.active = true;
        t.mismatch = None;
        t.overflow = false;
    });
    f();
    let (mismatch, overflow) = ALLOC.with_table(|t| {
        t.active = false;
        (t.mismatch.take(), t.overflow)
    });
    assert!(!overflow, "allocation table overflowed for {label}");
    if let Some((allocated, deallocated)) = mismatch {
        panic!("dealloc layout mismatch for {label}: allocated {allocated:?}, deallocated {deallocated:?}");
    }
}

#[test]
fn safetensors_view_data_preserves_alloc_layout_and_values() {
    let dtypes = [
        DType::U8,
        DType::U32,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::F16,
        DType::BF16,
        DType::F32,
        DType::F64,
        DType::F8E4M3,
    ];
    let base = Tensor::new(&[1.0f32, 2.0, 3.0, 4.0], &Device::Cpu).unwrap();
    for dtype in dtypes {
        let tensor = base.to_dtype(dtype).unwrap();
        let tensor_ref = &tensor;
        let mut serialized = Vec::new();
        assert_matching_dealloc_layout(&format!("{dtype:?}"), || {
            drop(<Tensor as View>::data(&tensor));
            drop(<&Tensor as View>::data(&tensor_ref));
            serialized = safetensors::serialize([("w", tensor_ref)], None).unwrap();
        });
        let reloaded = load_buffer(&serialized, &Device::Cpu).unwrap();
        let got = reloaded["w"]
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(got, [1.0, 2.0, 3.0, 4.0], "mismatch for {dtype:?}");
    }

    let empty = Tensor::zeros((0,), DType::F32, &Device::Cpu).unwrap();
    assert_matching_dealloc_layout("empty", || {
        assert!(<Tensor as View>::data(&empty).is_empty());
    });

    let scalar = Tensor::new(3.5f32, &Device::Cpu).unwrap();
    let mut scalar_bytes = Vec::new();
    assert_matching_dealloc_layout("scalar", || {
        scalar_bytes = safetensors::serialize([("s", &scalar)], None).unwrap();
    });
    assert_eq!(
        load_buffer(&scalar_bytes, &Device::Cpu).unwrap()["s"]
            .to_scalar::<f32>()
            .unwrap(),
        3.5
    );

    let narrowed = base.narrow(0, 1, 2).unwrap();
    let transposed = base.reshape((2, 2)).unwrap().t().unwrap();
    assert!(!transposed.is_contiguous());
    let transposed_f8 = base
        .to_dtype(DType::F8E4M3)
        .unwrap()
        .reshape((2, 2))
        .unwrap()
        .t()
        .unwrap();
    assert!(!transposed_f8.is_contiguous());
    let mut bytes = Vec::new();
    assert_matching_dealloc_layout("views", || {
        bytes = safetensors::serialize(
            [("n", &narrowed), ("t", &transposed), ("f8", &transposed_f8)],
            None,
        )
        .unwrap();
    });
    let reloaded = load_buffer(&bytes, &Device::Cpu).unwrap();
    assert_eq!(reloaded["n"].to_vec1::<f32>().unwrap(), [2.0, 3.0]);
    assert_eq!(
        reloaded["t"].to_vec2::<f32>().unwrap(),
        vec![vec![1.0, 3.0], vec![2.0, 4.0]]
    );
    assert_eq!(
        reloaded["f8"]
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap(),
        vec![vec![1.0, 3.0], vec![2.0, 4.0]]
    );
}
