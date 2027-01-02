//! Tensor ops.
//!

use candle::{CpuStorage, DType, Layout, Module, Result, Shape, Tensor, D};
use rayon::prelude::*;

/// Applies the softmax function to the input tensor, rescaling the element so that elements on
/// a slice of fixed index on dimension `dim` are between 0 and 1 and sum to 1.
///
/// ```rust
/// use candle::{Tensor, Device, test_utils::to_vec2_round};
/// let a = Tensor::new(&[[0f32, 1., 0., 1.], [-2., 2., 3., -3.]], &Device::Cpu)?;
/// let a = candle_nn::ops::softmax(&a, 1)?;
/// assert_eq!(
///     to_vec2_round(&a, 4)?,
///     &[
///         [0.1345, 0.3655, 0.1345, 0.3655],
///         [0.0049, 0.2671, 0.7262, 0.0018]
///     ]);
/// # Ok::<(), candle::Error>(())
/// ```
pub fn softmax<D: candle::shape::Dim>(xs: &Tensor, dim: D) -> Result<Tensor> {
    let dim = dim.to_index(xs.shape(), "softmax")?;
    let max = xs.max_keepdim(dim)?;
    let diff = xs.broadcast_sub(&max)?;
    let num = diff.exp()?;
    let den = num.sum_keepdim(dim)?;
    num.broadcast_div(&den)
}

pub fn log_softmax<D: candle::shape::Dim>(xs: &Tensor, d: D) -> Result<Tensor> {
    let d = d.to_index(xs.shape(), "log-softmax")?;
    let max = xs.max_keepdim(d)?;
    let diff = xs.broadcast_sub(&max)?;
    let sum_exp = diff.exp()?.sum_keepdim(d)?;
    let log_sm = diff.broadcast_sub(&sum_exp.log()?)?;
    Ok(log_sm)
}

pub fn silu(xs: &Tensor) -> Result<Tensor> {
    xs.silu()
}

pub fn swiglu(xs: &Tensor) -> Result<Tensor> {
    let xs = xs.chunk(2, D::Minus1)?;
    &xs[0].silu()? * &xs[1]
}

struct Sigmoid;

impl candle::CustomOp1 for Sigmoid {
    fn name(&self) -> &'static str {
        "sigmoid"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        use candle::backend::BackendStorage;

        fn fwd<T: num_traits::Float>(v: T) -> T {
            (v.neg().exp() + T::one()).recip()
        }

        // FIXME: using `candle::map_dtype` causes compilation errors.
        let storage = match storage {
            CpuStorage::BF16(slice) => {
                CpuStorage::BF16(candle::cpu_backend::unary_map(slice, layout, fwd))
            }
            CpuStorage::F16(slice) => {
                CpuStorage::F16(candle::cpu_backend::unary_map(slice, layout, fwd))
            }
            CpuStorage::F32(slice) => {
                CpuStorage::F32(candle::cpu_backend::unary_map(slice, layout, fwd))
            }
            CpuStorage::F64(slice) => {
                CpuStorage::F64(candle::cpu_backend::unary_map(slice, layout, fwd))
            }
            _ => Err(candle::Error::UnsupportedDTypeForOp(
                storage.dtype(),
                self.name(),
            ))?,
        };
        Ok((storage, layout.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        storage: &candle::CudaStorage,
        layout: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::backend::BackendStorage;
        use candle::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits,
        };
        use candle::cuda_backend::SlicePtrOrNull;
        use candle::cuda_backend::{kernel_name, kernels, Map1, WrapErr};
        use candle::{CudaDevice, WithDType};

        struct S;
        impl Map1 for S {
            fn f<T: DeviceRepr + WithDType + ValidAsZeroBits>(
                &self,
                src: &CudaSlice<T>,
                dev: &CudaDevice,
                layout: &Layout,
            ) -> Result<CudaSlice<T>> {
                let shape = layout.shape();
                let dims = shape.dims();
                let el_count = shape.elem_count();
                let cfg = LaunchConfig::for_num_elems(el_count as u32);
                let ds = SlicePtrOrNull::params_from_layout(dev, layout)?;
                let src = &src.slice(layout.start_offset()..);
                let func = dev.get_or_load_func(&kernel_name::<T>("usigmoid"), &kernels::UNARY)?;
                // SAFETY: Set later by running the kernel.
                let out = unsafe { dev.alloc::<T>(el_count)? };

                let mut builder = func.builder();
                candle::builder_arg!(builder, el_count, dims.len());
                ds.builder_arg(&mut builder);
                builder.arg(src);
                builder.arg(&out);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(out)
            }
        }

        let dev = storage.device();
        let slice = S.map(&storage.slice, dev, layout)?;
        let dst = candle::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, layout.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        storage: &candle::MetalStorage,
        layout: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        use candle::MetalError;
        let device = storage.device();
        let dtype = storage.dtype();
        let shape = layout.shape();
        let el_count = shape.elem_count();
        let buffer = device
            .new_buffer_builder()
            .with_size_for(el_count, dtype)
            .with_label("sigmoid")
            .build()?;
        let encoder = device.command_encoder()?;
        encoder.set_label("sigmoid");
        let src = candle_metal_kernels::BufferOffset {
            buffer: storage.buffer(),
            offset_in_bytes: layout.start_offset() * storage.dtype().size_in_bytes(),
        };

        if layout.is_contiguous() {
            use candle_metal_kernels::unary::contiguous;
            let kernel_name = match dtype {
                DType::F16 => contiguous::sigmoid::HALF,
                DType::F32 => contiguous::sigmoid::FLOAT,
                DType::BF16 => contiguous::sigmoid::BFLOAT,
                dtype => {
                    candle::bail!("Metal contiguous unary sigmoid {dtype:?} not implemented")
                }
            };
            candle_metal_kernels::call_unary_contiguous(
                device.metal_device(),
                &encoder,
                device.kernels(),
                kernel_name,
                dtype.size_in_bytes(),
                el_count,
                src,
                &buffer,
            )
            .map_err(MetalError::from)?;
        } else {
            use candle_metal_kernels::unary::strided;
            let kernel_name = match dtype {
                DType::F16 => strided::sigmoid::HALF,
                DType::F32 => strided::sigmoid::FLOAT,
                DType::BF16 => strided::sigmoid::BFLOAT,
                dtype => {
                    candle::bail!("Metal strided unary sigmoid {dtype:?} not implemented")
                }
            };
            let dst = candle_metal_kernels::BufferOffset::zero_offset(&buffer);
            candle_metal_kernels::call_unary_strided(
                device.metal_device(),
                &encoder,
                device.kernels(),
                kernel_name,
                layout.dims(),
                src,
                layout.stride(),
                dst,
            )
            .map_err(MetalError::from)?;
        }

        let new_storage = candle::MetalStorage::new(buffer, device.clone(), el_count, dtype);
        Ok((new_storage, layout.shape().clone()))
    }

    fn bwd(&self, _arg: &Tensor, res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
        // d/dx sigmoid(x) = (1 - sigmoid(x)) * sigmoid(x)
        let d_dx_sigmoid = res.ones_like()?.sub(res)?.mul(res)?;
        Ok(Some(grad_res.mul(&d_dx_sigmoid)?))
    }
}

pub fn sigmoid(xs: &Tensor) -> Result<Tensor> {
    xs.apply_op1(Sigmoid)
}

pub fn hard_sigmoid(xs: &Tensor) -> Result<Tensor> {
    if xs.device().is_cpu() {
        xs.apply_op1(activation_simd::HardSigmoid)
    } else {
        ((xs + 3.0)? / 6.0)?.clamp(0f32, 1f32)
    }
}

pub fn mish(xs: &Tensor) -> Result<Tensor> {
    if xs.device().is_cpu() {
        xs.apply_op1(activation_simd::Mish)
    } else {
        xs * (1.0 + xs.exp()?)?.log()?.tanh()
    }
}

pub fn leaky_relu(xs: &Tensor, negative_slope: f64) -> Result<Tensor> {
    if xs.device().is_cpu() {
        xs.apply_op1(activation_simd::LeakyRelu { negative_slope })
    } else {
        let zeros = xs.zeros_like()?;
        xs.maximum(&zeros)? + xs.minimum(&zeros)? * negative_slope
    }
}

pub fn selu(xs: &Tensor, alpha: f32, gamma: f32) -> Result<Tensor> {
    if xs.device().is_cpu() {
        xs.apply_op1(activation_simd::Selu { alpha, gamma })
    } else {
        let is_pos = xs.gt(0f64)?;
        let alpha_t = Tensor::full(alpha, xs.dims(), xs.device())?.to_dtype(xs.dtype())?;
        let neg = xs.exp()?.mul(&alpha_t)?.sub(&alpha_t)?;
        let selu = is_pos.where_cond(xs, &neg)?;
        let gamma_t = Tensor::full(gamma, xs.dims(), xs.device())?.to_dtype(xs.dtype())?;
        selu.broadcast_mul(&gamma_t)
    }
}

pub fn dropout(xs: &Tensor, drop_p: f32) -> Result<Tensor> {
    // This implementation is inefficient as it stores the full mask for the backward pass.
    // Instead we could just store the seed and have a specialized kernel that would both
    // generate the random mask and apply it.
    // Another easier optimization would be to be able to generate boolean mask using just a bit of
    // entropy per element rather than generating a full float per element.
    if !(0. ..1.).contains(&drop_p) {
        candle::bail!("dropout probability has to be in [0, 1), got {drop_p}")
    }
    let rand = Tensor::rand(0f32, 1f32, xs.shape(), xs.device())?;
    let scale = 1.0 / (1.0 - drop_p as f64);
    let drop_p = Tensor::new(drop_p, xs.device())?.broadcast_as(xs.shape())?;
    let mask = (rand.ge(&drop_p)?.to_dtype(xs.dtype())? * scale)?;
    xs * mask
}

#[derive(Clone, Debug)]
pub struct Dropout {
    drop_p: f32,
}

impl Dropout {
    pub fn new(drop_p: f32) -> Dropout {
        Self { drop_p }
    }

    pub fn forward(&self, xs: &Tensor, train: bool) -> Result<Tensor> {
        if train {
            dropout(xs, self.drop_p)
        } else {
            Ok(xs.clone())
        }
    }
}

impl candle::ModuleT for Dropout {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Result<Tensor> {
        self.forward(xs, train)
    }
}

struct SoftmaxLastDim;

impl candle::CustomOp1 for SoftmaxLastDim {
    fn name(&self) -> &'static str {
        "softmax-last-dim"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        fn softmax<T: candle::WithDType + num_traits::Float>(
            src: &[T],
            layout: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            let src = match layout.contiguous_offsets() {
                None => candle::bail!("input has to be contiguous"),
                Some((o1, o2)) => &src[o1..o2],
            };
            let el_count = layout.shape().elem_count();
            let dims = layout.shape().dims();
            let dim_m1 = dims[dims.len() - 1];
            let mut dst = vec![T::zero(); el_count];
            src.par_chunks(dim_m1)
                .zip(dst.par_chunks_mut(dim_m1))
                .for_each(|(src, dst)| {
                    let mut max = T::neg_infinity();
                    unsafe { T::vec_reduce_max(src.as_ptr(), &mut max, dim_m1) };
                    for (s, d) in src.iter().zip(dst.iter_mut()) {
                        *d = (*s - max).exp();
                    }
                    let mut sum_exp = T::zero();
                    unsafe { T::vec_reduce_sum(dst.as_ptr(), &mut sum_exp, dim_m1) };
                    for d in dst.iter_mut() {
                        *d /= sum_exp
                    }
                });
            let storage = candle::WithDType::to_cpu_storage_owned(dst);
            Ok((storage, Shape::from_dims(dims)))
        }

        match storage {
            CpuStorage::BF16(slice) => softmax::<half::bf16>(slice, layout),
            CpuStorage::F16(slice) => softmax::<half::f16>(slice, layout),
            CpuStorage::F32(slice) => softmax::<f32>(slice, layout),
            CpuStorage::F64(slice) => softmax::<f64>(slice, layout),
            _ => candle::bail!("unsupported dtype for softmax {:?}", storage),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        storage: &candle::CudaStorage,
        layout: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
        };
        use candle::cuda_backend::{kernel_name, kernels, Map1, WrapErr};
        use candle::{CudaDevice, WithDType};

        struct S;
        impl Map1 for S {
            fn f<T: DeviceRepr + WithDType>(
                &self,
                src: &CudaSlice<T>,
                dev: &CudaDevice,
                layout: &Layout,
            ) -> Result<CudaSlice<T>> {
                let src = match layout.contiguous_offsets() {
                    None => candle::bail!("input has to be contiguous"),
                    Some((o1, o2)) => src.slice(o1..o2),
                };
                let el = layout.shape().elem_count();
                let dims = layout.shape().dims();
                let dim_m1 = dims[dims.len() - 1];
                let (n_rows, n_cols) = (el / dim_m1, dim_m1);

                let cfg = LaunchConfig {
                    grid_dim: (n_rows as u32, 1, 1),
                    block_dim: (1, 32, 1),
                    shared_mem_bytes: 0,
                };
                let func = dev.get_or_load_func(&kernel_name::<T>("softmax"), &kernels::REDUCE)?;
                // SAFETY: Set later by running the kernel.
                let dst = unsafe { dev.alloc::<T>(el)? };
                let mut builder = func.builder();
                builder.arg(&src);
                builder.arg(&dst);
                candle::builder_arg!(builder, n_cols as i32);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(dst)
            }
        }

        use candle::backend::BackendStorage;
        let dev = storage.device();
        let slice = S.map(&storage.slice, dev, layout)?;
        let dst = candle::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, layout.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        storage: &candle::MetalStorage,
        layout: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        let device = storage.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("softmax");
        let kernels = device.kernels();
        let name = match storage.dtype() {
            DType::F32 => "softmax_f32",
            DType::F16 => "softmax_f16",
            DType::BF16 => "softmax_bf16",
            dtype => candle::bail!("softmax-last-dim is not implemented for {dtype:?}"),
        };

        let n = layout.stride().len();
        if !(layout.is_contiguous() && layout.stride()[n - 1] == 1) {
            candle::bail!("Non contiguous softmax-last-dim is not implemented");
        }

        let last_dim = layout.dims()[layout.shape().rank() - 1];
        let elem_count = layout.shape().elem_count();
        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, storage.dtype())
            .with_label("softmax")
            .build()?;
        candle_metal_kernels::call_last_softmax(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            elem_count,
            last_dim,
            storage.buffer(),
            layout.start_offset() * storage.dtype().size_in_bytes(),
            &output,
        )
        .map_err(candle::Error::wrap)?;
        let newstorage =
            candle::MetalStorage::new(output, device.clone(), elem_count, storage.dtype());
        Ok((newstorage, layout.shape().clone()))
    }
}

pub fn softmax_last_dim(xs: &Tensor) -> Result<Tensor> {
    xs.apply_op1_no_bwd(&SoftmaxLastDim)
}

#[derive(Debug, Clone)]
struct RmsNorm {
    eps: f32,
}

impl candle::CustomOp2 for RmsNorm {
    fn name(&self) -> &'static str {
        "rms-norm"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        use candle::backend::BackendStorage;

        let eps = self.eps;
        fn inner<
            T: candle::WithDType
                + num_traits::Float
                + num_traits::AsPrimitive<f32>
                + num_traits::FromPrimitive,
        >(
            src: &[T],
            layout: &Layout,
            alpha: &[T],
            alpha_layout: &Layout,
            eps: f32,
        ) -> Result<(CpuStorage, Shape)> {
            let src = match layout.contiguous_offsets() {
                None => candle::bail!("input has to be contiguous"),
                Some((o1, o2)) => &src[o1..o2],
            };
            let alpha = match alpha_layout.contiguous_offsets() {
                None => candle::bail!("alpha has to be contiguous"),
                Some((o1, o2)) => &alpha[o1..o2],
            };
            let el_count = layout.shape().elem_count();
            let dims = layout.shape().dims();
            let dim_m1 = dims[dims.len() - 1];
            let n_rows = el_count / dim_m1;
            let mut dst = vec![T::zero(); el_count];

            fn rms_row<
                T: candle::WithDType
                    + num_traits::Float
                    + num_traits::AsPrimitive<f32>
                    + num_traits::FromPrimitive,
            >(
                src: &[T],
                alpha: &[T],
                n: usize,
                eps: f32,
                dst: &mut [T],
            ) {
                let sum2 = src
                    .iter()
                    .map(|&v| {
                        let v = v.as_();
                        v * v
                    })
                    .sum::<f32>();
                let m = (sum2 / n as f32 + eps).sqrt();
                let m = T::from_f32(m).unwrap_or_else(T::nan);
                for ((d, s), alpha) in dst.iter_mut().zip(src.iter()).zip(alpha) {
                    *d = *s / m * *alpha
                }
            }

            if n_rows <= 32 {
                let n = dim_m1;
                for row in 0..n_rows {
                    let src = &src[row * n..(row + 1) * n];
                    let dst = &mut dst[row * n..(row + 1) * n];
                    rms_row(src, alpha, n, eps, dst);
                }
            } else {
                src.par_chunks(dim_m1)
                    .zip(dst.par_chunks_mut(dim_m1))
                    .for_each(|(src, dst)| {
                        let n = src.len();
                        rms_row(src, alpha, n, eps, dst);
                    });
            }
            let storage = candle::WithDType::to_cpu_storage_owned(dst);
            Ok((storage, Shape::from_dims(dims)))
        }

        use CpuStorage as C;
        match (s1, s2) {
            (C::BF16(s1), C::BF16(s2)) => inner::<half::bf16>(s1, l1, s2, l2, eps),
            (C::F16(s1), C::F16(s2)) => inner::<half::f16>(s1, l1, s2, l2, eps),
            (C::F32(s1), C::F32(s2)) => inner::<f32>(s1, l1, s2, l2, eps),
            _ => candle::bail!("unsupported dtype for rmsnorm {:?}", s1.dtype()),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
        };
        use candle::cuda_backend::{kernel_name, kernels, Map2, WrapErr};
        use candle::{CudaDevice, WithDType};

        struct S {
            eps: f32,
        }
        impl Map2 for S {
            fn f<T: DeviceRepr + WithDType>(
                &self,
                src: &CudaSlice<T>,
                layout: &Layout,
                alpha: &CudaSlice<T>,
                alpha_layout: &Layout,
                dev: &CudaDevice,
            ) -> Result<CudaSlice<T>> {
                let src = match layout.contiguous_offsets() {
                    None => candle::bail!("input has to be contiguous"),
                    Some((o1, o2)) => src.slice(o1..o2),
                };
                let alpha = match alpha_layout.contiguous_offsets() {
                    None => candle::bail!("alpha has to be contiguous"),
                    Some((o1, o2)) => alpha.slice(o1..o2),
                };
                let el = layout.shape().elem_count();
                let dims = layout.shape().dims();
                let dim_m1 = dims[dims.len() - 1];
                let (n_rows, n_cols) = (el / dim_m1, dim_m1);

                let block_size = if n_cols < 1024 { 32 } else { 1024 };
                let cfg = LaunchConfig {
                    grid_dim: (n_rows as u32, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                };
                let func = dev.get_or_load_func(&kernel_name::<T>("rmsnorm"), &kernels::REDUCE)?;
                // SAFETY: Set later by running the kernel.
                let dst = unsafe { dev.alloc::<T>(el)? };
                let mut builder = func.builder();
                builder.arg(&src);
                builder.arg(&dst);
                builder.arg(&alpha);
                candle::builder_arg!(builder, n_cols as i32, block_size as i32, self.eps);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(dst)
            }
        }

        use candle::backend::BackendStorage;
        let dev = s1.device();
        let slice = S { eps: self.eps }.map(&s1.slice, l1, &s2.slice, l2, dev)?;
        let dst = candle::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle::MetalStorage,
        l1: &Layout,
        s2: &candle::MetalStorage,
        l2: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        let device = s1.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("rmsnorm");
        let kernels = device.kernels();
        let name = match (s1.dtype(), s2.dtype()) {
            (DType::F32, DType::F32) => "rmsnorm_f32",
            (DType::F16, DType::F16) => "rmsnorm_f16",
            (DType::BF16, DType::BF16) => "rmsnorm_bf16",
            (dt1, dt2) => candle::bail!("rmsnorm is not implemented for {dt1:?} {dt2:?}"),
        };

        if !(l1.is_contiguous() && l2.is_contiguous()) {
            candle::bail!("Non contiguous rmsnorm is not implemented");
        }

        let last_dim = l1.dims()[l1.shape().rank() - 1];
        let elem_count = l1.shape().elem_count();
        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, s1.dtype())
            .with_label("rmsnorm")
            .build()?;
        candle_metal_kernels::call_rms_norm(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            elem_count,
            last_dim,
            self.eps,
            s1.buffer(),
            l1.start_offset() * s1.dtype().size_in_bytes(),
            s2.buffer(),
            l2.start_offset() * s2.dtype().size_in_bytes(),
            &output,
        )
        .map_err(candle::Error::wrap)?;
        let newstorage = candle::MetalStorage::new(output, device.clone(), elem_count, s1.dtype());
        Ok((newstorage, l1.shape().clone()))
    }
}

pub fn rms_norm_slow(x: &Tensor, alpha: &Tensor, eps: f32) -> Result<Tensor> {
    let x_dtype = x.dtype();
    let internal_dtype = match x_dtype {
        DType::F16 | DType::BF16 => DType::F32,
        d => d,
    };
    let hidden_size = x.dim(D::Minus1)?;
    let x = x.to_dtype(internal_dtype)?;
    let norm_x = (x.sqr()?.sum_keepdim(D::Minus1)? / hidden_size as f64)?;
    let x_normed = x.broadcast_div(&(norm_x + eps as f64)?.sqrt()?)?;
    x_normed.to_dtype(x_dtype)?.broadcast_mul(alpha)
}

pub fn rms_norm(xs: &Tensor, alpha: &Tensor, eps: f32) -> Result<Tensor> {
    let hidden_size_xs = xs.dim(D::Minus1)?;
    let hidden_size_alpha = alpha.dims1()?;
    if hidden_size_xs != hidden_size_alpha {
        candle::bail!(
            "shape mismatch in rms-norm {:?} {:?}",
            xs.shape(),
            alpha.shape()
        )
    }
    xs.apply_op2_no_bwd(alpha, &RmsNorm { eps })
}

#[derive(Debug, Clone)]
struct LayerNorm {
    eps: f32,
}

impl candle::CustomOp3 for LayerNorm {
    fn name(&self) -> &'static str {
        "layer-norm"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        use candle::backend::BackendStorage;

        let eps = self.eps;
        fn inner<
            T: candle::WithDType
                + num_traits::Float
                + num_traits::AsPrimitive<f32>
                + num_traits::FromPrimitive,
        >(
            src: &[T],
            layout: &Layout,
            alpha: &[T],
            alpha_layout: &Layout,
            beta: &[T],
            beta_layout: &Layout,
            eps: f32,
        ) -> Result<(CpuStorage, Shape)> {
            let src = match layout.contiguous_offsets() {
                None => candle::bail!("input has to be contiguous"),
                Some((o1, o2)) => &src[o1..o2],
            };
            let alpha = match alpha_layout.contiguous_offsets() {
                None => candle::bail!("alpha has to be contiguous"),
                Some((o1, o2)) => &alpha[o1..o2],
            };
            let beta = match beta_layout.contiguous_offsets() {
                None => candle::bail!("beta has to be contiguous"),
                Some((o1, o2)) => &beta[o1..o2],
            };
            let el_count = layout.shape().elem_count();
            let dims = layout.shape().dims();
            let dim_m1 = dims[dims.len() - 1];
            let mut dst = vec![T::zero(); el_count];
            src.par_chunks(dim_m1)
                .zip(dst.par_chunks_mut(dim_m1))
                .for_each(|(src, dst)| {
                    let mut sum = 0f32;
                    let mut sum2 = 0f32;
                    for v in src {
                        let v = v.as_();
                        sum += v;
                        sum2 += v * v;
                    }
                    let mean = sum / dim_m1 as f32;
                    let var = sum2 / dim_m1 as f32 - mean * mean;
                    let inv_std = (var + eps).sqrt().recip();
                    for ((d, s), (alpha, beta)) in
                        dst.iter_mut().zip(src.iter()).zip(alpha.iter().zip(beta))
                    {
                        let alpha = alpha.as_();
                        let beta = beta.as_();
                        let d_ = (s.as_() - mean) * inv_std * alpha + beta;
                        *d = T::from_f32(d_).unwrap_or_else(T::nan);
                    }
                });
            let storage = candle::WithDType::to_cpu_storage_owned(dst);
            Ok((storage, Shape::from_dims(dims)))
        }

        use CpuStorage as C;
        match (s1, s2, s3) {
            (C::BF16(s1), C::BF16(s2), C::BF16(s3)) => {
                inner::<half::bf16>(s1, l1, s2, l2, s3, l3, eps)
            }
            (C::F16(s1), C::F16(s2), C::F16(s3)) => inner::<half::f16>(s1, l1, s2, l2, s3, l3, eps),
            (C::F32(s1), C::F32(s2), C::F32(s3)) => inner::<f32>(s1, l1, s2, l2, s3, l3, eps),
            _ => candle::bail!("unsupported dtype for rmsnorm {:?}", s1.dtype()),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
        s3: &candle::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
        };
        use candle::cuda_backend::{kernel_name, kernels, Map3, WrapErr};
        use candle::{CudaDevice, WithDType};

        struct S {
            eps: f32,
        }
        impl Map3 for S {
            fn f<T: DeviceRepr + WithDType>(
                &self,
                src: &CudaSlice<T>,
                layout: &Layout,
                alpha: &CudaSlice<T>,
                alpha_layout: &Layout,
                beta: &CudaSlice<T>,
                beta_layout: &Layout,
                dev: &CudaDevice,
            ) -> Result<CudaSlice<T>> {
                let src = match layout.contiguous_offsets() {
                    None => candle::bail!("input has to be contiguous"),
                    Some((o1, o2)) => src.slice(o1..o2),
                };
                let alpha = match alpha_layout.contiguous_offsets() {
                    None => candle::bail!("alpha has to be contiguous"),
                    Some((o1, o2)) => alpha.slice(o1..o2),
                };
                let beta = match beta_layout.contiguous_offsets() {
                    None => candle::bail!("beta has to be contiguous"),
                    Some((o1, o2)) => beta.slice(o1..o2),
                };
                let el = layout.shape().elem_count();
                let dims = layout.shape().dims();
                let dim_m1 = dims[dims.len() - 1];
                let (n_rows, n_cols) = (el / dim_m1, dim_m1);

                let block_size = if n_cols < 1024 { 32 } else { 1024 };
                let cfg = LaunchConfig {
                    grid_dim: (n_rows as u32, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                };
                let func =
                    dev.get_or_load_func(&kernel_name::<T>("layernorm"), &kernels::REDUCE)?;
                // SAFETY: Set later by running the kernel.
                let dst = unsafe { dev.alloc::<T>(el)? };
                let mut builder = func.builder();
                builder.arg(&src);
                builder.arg(&dst);
                builder.arg(&alpha);
                builder.arg(&beta);
                candle::builder_arg!(builder, n_cols as i32, block_size as i32, self.eps);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(dst)
            }
        }

        use candle::backend::BackendStorage;
        let dev = s1.device();
        let slice = S { eps: self.eps }.map(&s1.slice, l1, &s2.slice, l2, &s3.slice, l3, dev)?;
        let dst = candle::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle::MetalStorage,
        l1: &Layout,
        s2: &candle::MetalStorage,
        l2: &Layout,
        s3: &candle::MetalStorage,
        l3: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        let device = s1.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("layernorm");
        let kernels = device.kernels();
        let name = match (s1.dtype(), s2.dtype(), s3.dtype()) {
            (DType::F32, DType::F32, DType::F32) => "layernorm_f32",
            (DType::F16, DType::F16, DType::F16) => "layernorm_f16",
            (DType::BF16, DType::BF16, DType::BF16) => "layernorm_bf16",
            (dt1, dt2, dt3) => {
                candle::bail!("layernorm is not implemented for {dt1:?} {dt2:?} {dt3:?}")
            }
        };

        if !(l1.is_contiguous() && l2.is_contiguous() && l3.is_contiguous()) {
            candle::bail!("Non contiguous layernorm is not implemented");
        }

        let last_dim = l1.dims()[l1.shape().rank() - 1];
        let elem_count = l1.shape().elem_count();
        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, s1.dtype())
            .with_label("layernorm")
            .build()?;
        candle_metal_kernels::call_layer_norm(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            elem_count,
            last_dim,
            self.eps,
            s1.buffer(),
            l1.start_offset() * s1.dtype().size_in_bytes(),
            s2.buffer(),
            l2.start_offset() * s2.dtype().size_in_bytes(),
            s3.buffer(),
            l3.start_offset() * s3.dtype().size_in_bytes(),
            &output,
        )
        .map_err(candle::Error::wrap)?;
        let newstorage = candle::MetalStorage::new(output, device.clone(), elem_count, s1.dtype());
        Ok((newstorage, l1.shape().clone()))
    }
}

pub fn layer_norm_slow(x: &Tensor, alpha: &Tensor, beta: &Tensor, eps: f32) -> Result<Tensor> {
    let x_dtype = x.dtype();
    let internal_dtype = match x_dtype {
        DType::F16 | DType::BF16 => DType::F32,
        d => d,
    };
    let hidden_size = x.dim(D::Minus1)?;
    let x = x.to_dtype(internal_dtype)?;
    let x = {
        let mean_x = (x.sum_keepdim(D::Minus1)? / hidden_size as f64)?;
        x.broadcast_sub(&mean_x)?
    };
    let norm_x = (x.sqr()?.sum_keepdim(D::Minus1)? / hidden_size as f64)?;
    let x_normed = x.broadcast_div(&(norm_x + eps as f64)?.sqrt()?)?;
    x_normed
        .to_dtype(x_dtype)?
        .broadcast_mul(alpha)?
        .broadcast_add(beta)
}

pub fn layer_norm(xs: &Tensor, alpha: &Tensor, beta: &Tensor, eps: f32) -> Result<Tensor> {
    let hidden_size_xs = xs.dim(D::Minus1)?;
    let hidden_size_alpha = alpha.dims1()?;
    let hidden_size_beta = beta.dims1()?;
    if hidden_size_xs != hidden_size_alpha || hidden_size_xs != hidden_size_beta {
        candle::bail!(
            "shape mismatch in layer-norm src: {:?} alpha: {:?} beta: {:?}",
            xs.shape(),
            alpha.shape(),
            beta.shape()
        )
    }
    xs.apply_op3_no_bwd(alpha, beta, &LayerNorm { eps })
}

// https://pytorch.org/docs/stable/generated/torch.nn.PixelShuffle.html
pub fn pixel_shuffle(xs: &Tensor, upscale_factor: usize) -> Result<Tensor> {
    let (b_size, c, h, w) = xs.dims4()?;
    let out_c = c / upscale_factor / upscale_factor;
    xs.reshape((b_size, out_c, upscale_factor, upscale_factor, h, w))?
        .permute((0, 1, 4, 2, 5, 3))?
        .reshape((b_size, out_c, h * upscale_factor, w * upscale_factor))
}

pub fn pixel_unshuffle(xs: &Tensor, downscale_factor: usize) -> Result<Tensor> {
    let (b_size, c, h, w) = xs.dims4()?;
    let out_c = c * downscale_factor * downscale_factor;
    xs.reshape((
        b_size,
        c,
        h / downscale_factor,
        downscale_factor,
        w / downscale_factor,
        downscale_factor,
    ))?
    .permute((0, 1, 3, 5, 2, 4))?
    .reshape((b_size, out_c, h / downscale_factor, w / downscale_factor))
}

mod activation_simd {
    use candle::backend::BackendStorage;
    use candle::{CpuStorage, DType, Layout, Result, Shape, Tensor};

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    use std::arch::x86_64::*;
    use std::sync::OnceLock;

    #[derive(Clone, Copy, Debug)]
    pub(super) struct HardSigmoid;

    #[derive(Clone, Copy, Debug)]
    pub(super) struct Mish;

    #[derive(Clone, Copy, Debug)]
    pub(super) struct LeakyRelu {
        pub(super) negative_slope: f64,
    }

    #[derive(Clone, Copy, Debug)]
    pub(super) struct Selu {
        pub(super) alpha: f32,
        pub(super) gamma: f32,
    }

    #[derive(Clone, Copy)]
    pub(super) enum ActivationKind {
        HardSigmoid,
        Mish,
        LeakyRelu(f64),
        Selu { alpha: f32, gamma: f32 },
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[derive(Clone, Copy)]
    pub(super) struct X86Features {
        pub(super) avx512f: bool,
        pub(super) avx512bw: bool,
        pub(super) avx512vl: bool,
        pub(super) avx2: bool,
        pub(super) fma: bool,
        pub(super) f16c: bool,
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub(super) fn x86_features() -> X86Features {
        static FEATS: OnceLock<X86Features> = OnceLock::new();
        *FEATS.get_or_init(|| X86Features {
            avx512f: is_x86_feature_detected!("avx512f"),
            avx512bw: is_x86_feature_detected!("avx512bw"),
            avx512vl: is_x86_feature_detected!("avx512vl"),
            avx2: is_x86_feature_detected!("avx2"),
            fma: is_x86_feature_detected!("fma"),
            f16c: is_x86_feature_detected!("f16c"),
        })
    }

    fn alloc_uninit_vec<T: Copy>(len: usize) -> Vec<T> {
        let mut v: Vec<T> = Vec::with_capacity(len);
        // SAFETY: Callers unconditionally initialize all `len` elements before reading or returning `v`.
        #[allow(clippy::uninit_vec)]
        unsafe {
            v.set_len(len);
        }
        v
    }

    // Multi-core binary range splitting avoids thread-pool wake-up overhead on L1/L2 tensors
    // while saturating L3/DRAM bandwidth once src+dst exceeds private L2 capacity (>= 4 MiB/side).
    const PAR_MIN_BYTES: usize = 4 * 1024 * 1024;
    const MIN_CHUNK_BYTES: usize = 512 * 1024;

    fn par_split_mut<T: Send>(
        slice: &mut [T],
        elem_offset: usize,
        min_chunk_elems: usize,
        f: &(impl Fn(usize, &mut [T]) + Send + Sync),
    ) {
        if slice.len() <= min_chunk_elems * 2 {
            f(elem_offset, slice);
            return;
        }
        let mid = slice.len() / 2;
        let (left, right) = slice.split_at_mut(mid);
        rayon::join(
            || par_split_mut(left, elem_offset, min_chunk_elems, f),
            || par_split_mut(right, elem_offset + mid, min_chunk_elems, f),
        );
    }

    #[inline]
    fn hard_sigmoid_f32_scalar(v: f32) -> f32 {
        ((v + 3.0) / 6.0).clamp(0.0, 1.0)
    }

    #[inline]
    fn leaky_relu_f32_scalar(v: f32, slope: f32) -> f32 {
        if v > 0.0 {
            v
        } else {
            v * slope
        }
    }

    #[inline]
    fn selu_f32_scalar(v: f32, gamma: f32, ga: f32) -> f32 {
        if v > 0.0 {
            gamma * v
        } else {
            ga * v.exp_m1()
        }
    }

    #[inline]
    fn mish_f32_scalar(v: f32) -> f32 {
        let sp = v.max(0.0) + (-v.abs()).exp().ln_1p();
        v * sp.tanh()
    }

    #[inline]
    fn hard_sigmoid_f64_scalar(v: f64) -> f64 {
        ((v + 3.0) / 6.0).clamp(0.0, 1.0)
    }

    #[inline]
    fn leaky_relu_f64_scalar(v: f64, slope: f64) -> f64 {
        if v > 0.0 {
            v
        } else {
            v * slope
        }
    }

    #[inline]
    fn selu_f64_scalar(v: f64, gamma: f64, ga: f64) -> f64 {
        if v > 0.0 {
            gamma * v
        } else {
            ga * v.exp_m1()
        }
    }

    #[inline]
    fn mish_f64_scalar(v: f64) -> f64 {
        let sp = v.max(0.0) + (-v.abs()).exp().ln_1p();
        v * sp.tanh()
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn cvt_f32x16_to_bf16x16_rne(v: __m512) -> __m256i {
        let u = _mm512_castps_si512(v);
        let lsb = _mm512_and_si512(_mm512_srli_epi32::<16>(u), _mm512_set1_epi32(1));
        let bias = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb);
        let rounded = _mm512_srli_epi32::<16>(_mm512_add_epi32(u, bias));
        let is_nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v);
        let nan_quiet = _mm512_mask_blend_epi32(is_nan, rounded, _mm512_set1_epi32(0x7FC0));
        _mm512_cvtepi32_epi16(nan_quiet)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn cvt_f32x8_to_bf16x8_rne(v: __m256) -> __m128i {
        let u = _mm256_castps_si256(v);
        let lsb = _mm256_and_si256(_mm256_srli_epi32::<16>(u), _mm256_set1_epi32(1));
        let bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
        let rounded = _mm256_srli_epi32::<16>(_mm256_add_epi32(u, bias));
        let is_nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v);
        let nan_quiet = _mm256_blendv_ps(
            _mm256_castsi256_ps(rounded),
            _mm256_castsi256_ps(_mm256_set1_epi32(0x7FC0)),
            is_nan,
        );
        let lo = _mm256_castsi256_si128(_mm256_castps_si256(nan_quiet));
        let hi = _mm256_extracti128_si256::<1>(_mm256_castps_si256(nan_quiet));
        _mm_packus_epi32(lo, hi)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn expm1_neg_f32x16(x: __m512) -> __m512 {
        let min_x = _mm512_set1_ps(-103.972_084);
        let xc = _mm512_mask_blend_ps(_mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, min_x), x, min_x);
        let n = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm512_mul_ps(xc, _mm512_set1_ps(std::f32::consts::LOG2_E)),
        );
        let r = _mm512_sub_ps(
            _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693_145_75), xc),
            _mm512_mul_ps(n, _mm512_set1_ps(1.428_606_8e-6)),
        );
        // Horner degree-6 polynomial for r * (1 + r*(1/2 + r*(1/6 + r*(1/24 + r*(1/120 + r/720)))))
        let q = _mm512_fmadd_ps(
            r,
            _mm512_fmadd_ps(
                r,
                _mm512_fmadd_ps(
                    r,
                    _mm512_fmadd_ps(
                        r,
                        _mm512_fmadd_ps(
                            r,
                            _mm512_set1_ps(1.0 / 720.0),
                            _mm512_set1_ps(1.0 / 120.0),
                        ),
                        _mm512_set1_ps(1.0 / 24.0),
                    ),
                    _mm512_set1_ps(1.0 / 6.0),
                ),
                _mm512_set1_ps(0.5),
            ),
            _mm512_set1_ps(1.0),
        );
        let poly = _mm512_mul_ps(r, q);
        let exp_bits = _mm512_max_epi32(
            _mm512_slli_epi32::<23>(_mm512_add_epi32(
                _mm512_cvtps_epi32(n),
                _mm512_set1_epi32(127),
            )),
            _mm512_setzero_si512(),
        );
        let pow2n = _mm512_castsi512_ps(exp_bits);
        _mm512_fmadd_ps(pow2n, poly, _mm512_sub_ps(pow2n, _mm512_set1_ps(1.0)))
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn exp_neg_f32x16(x: __m512) -> __m512 {
        let min_x = _mm512_set1_ps(-87.336_54);
        let xc = _mm512_mask_blend_ps(_mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, min_x), x, min_x);
        let n = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm512_mul_ps(xc, _mm512_set1_ps(std::f32::consts::LOG2_E)),
        );
        let r = _mm512_sub_ps(
            _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693_145_75), xc),
            _mm512_mul_ps(n, _mm512_set1_ps(1.428_606_8e-6)),
        );
        let q = _mm512_fmadd_ps(
            r,
            _mm512_fmadd_ps(
                r,
                _mm512_fmadd_ps(
                    r,
                    _mm512_fmadd_ps(
                        r,
                        _mm512_fmadd_ps(
                            r,
                            _mm512_set1_ps(1.0 / 720.0),
                            _mm512_set1_ps(1.0 / 120.0),
                        ),
                        _mm512_set1_ps(1.0 / 24.0),
                    ),
                    _mm512_set1_ps(1.0 / 6.0),
                ),
                _mm512_set1_ps(0.5),
            ),
            _mm512_set1_ps(1.0),
        );
        let poly = _mm512_mul_ps(r, q);
        let exp_bits = _mm512_max_epi32(
            _mm512_slli_epi32::<23>(_mm512_add_epi32(
                _mm512_cvtps_epi32(n),
                _mm512_set1_epi32(127),
            )),
            _mm512_setzero_si512(),
        );
        let pow2n = _mm512_castsi512_ps(exp_bits);
        _mm512_fmadd_ps(pow2n, poly, pow2n)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn rcp24_f32x16(a: __m512) -> __m512 {
        let r = _mm512_rcp14_ps(a);
        _mm512_mul_ps(r, _mm512_fnmadd_ps(a, r, _mm512_set1_ps(2.0)))
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn mish_f32x16(v: __m512) -> __m512 {
        let abs_v = _mm512_andnot_ps(_mm512_set1_ps(-0.0), v);
        let u = exp_neg_f32x16(_mm512_sub_ps(_mm512_setzero_ps(), abs_v));
        let s = _mm512_mul_ps(u, rcp24_f32x16(_mm512_add_ps(u, _mm512_set1_ps(2.0))));
        let s2 = _mm512_mul_ps(s, s);
        let p = _mm512_fmadd_ps(
            s2,
            _mm512_fmadd_ps(
                s2,
                _mm512_fmadd_ps(
                    s2,
                    _mm512_fmadd_ps(
                        s2,
                        _mm512_fmadd_ps(s2, _mm512_set1_ps(1.0 / 11.0), _mm512_set1_ps(1.0 / 9.0)),
                        _mm512_set1_ps(1.0 / 7.0),
                    ),
                    _mm512_set1_ps(1.0 / 5.0),
                ),
                _mm512_set1_ps(1.0 / 3.0),
            ),
            _mm512_set1_ps(1.0),
        );
        let log1p_u = _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(2.0), s), p);
        let y = _mm512_add_ps(_mm512_max_ps(v, _mm512_setzero_ps()), log1p_u);
        let hi = _mm512_set1_ps(9.5);
        let yc = _mm512_mask_blend_ps(_mm512_cmp_ps_mask::<_CMP_GT_OQ>(y, hi), y, hi);
        let e2y_m1 = expm1_neg_f32x16(_mm512_add_ps(yc, yc));
        let th = _mm512_mul_ps(
            e2y_m1,
            rcp24_f32x16(_mm512_add_ps(e2y_m1, _mm512_set1_ps(2.0))),
        );
        _mm512_mul_ps(v, th)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn expm1_neg_f32x8(x: __m256) -> __m256 {
        let min_x = _mm256_set1_ps(-103.972_084);
        let xc = _mm256_blendv_ps(x, min_x, _mm256_cmp_ps::<_CMP_LT_OQ>(x, min_x));
        let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(xc, _mm256_set1_ps(std::f32::consts::LOG2_E)),
        );
        let r = _mm256_sub_ps(
            _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_145_75), xc),
            _mm256_mul_ps(n, _mm256_set1_ps(1.428_606_8e-6)),
        );
        let q = _mm256_fmadd_ps(
            r,
            _mm256_fmadd_ps(
                r,
                _mm256_fmadd_ps(
                    r,
                    _mm256_fmadd_ps(
                        r,
                        _mm256_fmadd_ps(
                            r,
                            _mm256_set1_ps(1.0 / 720.0),
                            _mm256_set1_ps(1.0 / 120.0),
                        ),
                        _mm256_set1_ps(1.0 / 24.0),
                    ),
                    _mm256_set1_ps(1.0 / 6.0),
                ),
                _mm256_set1_ps(0.5),
            ),
            _mm256_set1_ps(1.0),
        );
        let poly = _mm256_mul_ps(r, q);
        let exp_bits = _mm256_max_epi32(
            _mm256_slli_epi32::<23>(_mm256_add_epi32(
                _mm256_cvtps_epi32(n),
                _mm256_set1_epi32(127),
            )),
            _mm256_setzero_si256(),
        );
        let pow2n = _mm256_castsi256_ps(exp_bits);
        _mm256_fmadd_ps(pow2n, poly, _mm256_sub_ps(pow2n, _mm256_set1_ps(1.0)))
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn exp_neg_f32x8(x: __m256) -> __m256 {
        let min_x = _mm256_set1_ps(-87.336_54);
        let xc = _mm256_blendv_ps(x, min_x, _mm256_cmp_ps::<_CMP_LT_OQ>(x, min_x));
        let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(xc, _mm256_set1_ps(std::f32::consts::LOG2_E)),
        );
        let r = _mm256_sub_ps(
            _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_145_75), xc),
            _mm256_mul_ps(n, _mm256_set1_ps(1.428_606_8e-6)),
        );
        let q = _mm256_fmadd_ps(
            r,
            _mm256_fmadd_ps(
                r,
                _mm256_fmadd_ps(
                    r,
                    _mm256_fmadd_ps(
                        r,
                        _mm256_fmadd_ps(
                            r,
                            _mm256_set1_ps(1.0 / 720.0),
                            _mm256_set1_ps(1.0 / 120.0),
                        ),
                        _mm256_set1_ps(1.0 / 24.0),
                    ),
                    _mm256_set1_ps(1.0 / 6.0),
                ),
                _mm256_set1_ps(0.5),
            ),
            _mm256_set1_ps(1.0),
        );
        let poly = _mm256_mul_ps(r, q);
        let exp_bits = _mm256_max_epi32(
            _mm256_slli_epi32::<23>(_mm256_add_epi32(
                _mm256_cvtps_epi32(n),
                _mm256_set1_epi32(127),
            )),
            _mm256_setzero_si256(),
        );
        let pow2n = _mm256_castsi256_ps(exp_bits);
        _mm256_fmadd_ps(pow2n, poly, pow2n)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn rcp24_f32x8(a: __m256) -> __m256 {
        let r = _mm256_rcp_ps(a);
        let r = _mm256_mul_ps(r, _mm256_fnmadd_ps(a, r, _mm256_set1_ps(2.0)));
        _mm256_mul_ps(r, _mm256_fnmadd_ps(a, r, _mm256_set1_ps(2.0)))
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn mish_f32x8(v: __m256) -> __m256 {
        let abs_v = _mm256_andnot_ps(_mm256_set1_ps(-0.0), v);
        let u = exp_neg_f32x8(_mm256_sub_ps(_mm256_setzero_ps(), abs_v));
        let s = _mm256_mul_ps(u, rcp24_f32x8(_mm256_add_ps(u, _mm256_set1_ps(2.0))));
        let s2 = _mm256_mul_ps(s, s);
        let p = _mm256_fmadd_ps(
            s2,
            _mm256_fmadd_ps(
                s2,
                _mm256_fmadd_ps(
                    s2,
                    _mm256_fmadd_ps(
                        s2,
                        _mm256_fmadd_ps(s2, _mm256_set1_ps(1.0 / 11.0), _mm256_set1_ps(1.0 / 9.0)),
                        _mm256_set1_ps(1.0 / 7.0),
                    ),
                    _mm256_set1_ps(1.0 / 5.0),
                ),
                _mm256_set1_ps(1.0 / 3.0),
            ),
            _mm256_set1_ps(1.0),
        );
        let log1p_u = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(2.0), s), p);
        let y = _mm256_add_ps(_mm256_max_ps(v, _mm256_setzero_ps()), log1p_u);
        let hi = _mm256_set1_ps(9.5);
        let yc = _mm256_blendv_ps(y, hi, _mm256_cmp_ps::<_CMP_GT_OQ>(y, hi));
        let e2y_m1 = expm1_neg_f32x8(_mm256_add_ps(yc, yc));
        let th = _mm256_mul_ps(
            e2y_m1,
            rcp24_f32x8(_mm256_add_ps(e2y_m1, _mm256_set1_ps(2.0))),
        );
        _mm256_mul_ps(v, th)
    }

    #[inline]
    pub(super) fn eval_f32_scalar(v: f32, kind: ActivationKind) -> f32 {
        match kind {
            ActivationKind::HardSigmoid => hard_sigmoid_f32_scalar(v),
            ActivationKind::LeakyRelu(slope) => leaky_relu_f32_scalar(v, slope as f32),
            ActivationKind::Selu { alpha, gamma } => selu_f32_scalar(v, gamma, gamma * alpha),
            ActivationKind::Mish => mish_f32_scalar(v),
        }
    }

    #[inline]
    fn eval_f64_scalar(v: f64, kind: ActivationKind) -> f64 {
        match kind {
            ActivationKind::HardSigmoid => hard_sigmoid_f64_scalar(v),
            ActivationKind::LeakyRelu(slope) => leaky_relu_f64_scalar(v, slope),
            ActivationKind::Selu { alpha, gamma } => {
                selu_f64_scalar(v, gamma as f64, (gamma as f64) * (alpha as f64))
            }
            ActivationKind::Mish => mish_f64_scalar(v),
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) unsafe fn chunk_f32_avx512(
        src: *const f32,
        dst: *mut f32,
        offset: usize,
        len: usize,
        kind: ActivationKind,
    ) {
        let sp = src.add(offset);
        let dp = dst.add(offset);
        let mut i = 0usize;
        match kind {
            ActivationKind::HardSigmoid => {
                let c3 = _mm512_set1_ps(3.0);
                let inv6 = _mm512_set1_ps(1.0 / 6.0);
                let zero = _mm512_setzero_ps();
                let one = _mm512_set1_ps(1.0);
                while i + 64 <= len {
                    let v0 = _mm512_loadu_ps(sp.add(i));
                    let v1 = _mm512_loadu_ps(sp.add(i + 16));
                    let v2 = _mm512_loadu_ps(sp.add(i + 32));
                    let v3 = _mm512_loadu_ps(sp.add(i + 48));
                    let y0 = _mm512_mul_ps(_mm512_add_ps(v0, c3), inv6);
                    let y1 = _mm512_mul_ps(_mm512_add_ps(v1, c3), inv6);
                    let y2 = _mm512_mul_ps(_mm512_add_ps(v2, c3), inv6);
                    let y3 = _mm512_mul_ps(_mm512_add_ps(v3, c3), inv6);
                    let o0 = _mm512_min_ps(one, _mm512_max_ps(zero, y0));
                    let o1 = _mm512_min_ps(one, _mm512_max_ps(zero, y1));
                    let o2 = _mm512_min_ps(one, _mm512_max_ps(zero, y2));
                    let o3 = _mm512_min_ps(one, _mm512_max_ps(zero, y3));
                    _mm512_storeu_ps(dp.add(i), o0);
                    _mm512_storeu_ps(dp.add(i + 16), o1);
                    _mm512_storeu_ps(dp.add(i + 32), o2);
                    _mm512_storeu_ps(dp.add(i + 48), o3);
                    i += 64;
                }
                while i + 16 <= len {
                    let v = _mm512_loadu_ps(sp.add(i));
                    let y = _mm512_mul_ps(_mm512_add_ps(v, c3), inv6);
                    _mm512_storeu_ps(dp.add(i), _mm512_min_ps(one, _mm512_max_ps(zero, y)));
                    i += 16;
                }
                while i < len {
                    *dp.add(i) = hard_sigmoid_f32_scalar(*sp.add(i));
                    i += 1;
                }
            }
            ActivationKind::LeakyRelu(slope) => {
                let zero = _mm512_setzero_ps();
                let vslope = _mm512_set1_ps(slope as f32);
                while i + 64 <= len {
                    let v0 = _mm512_loadu_ps(sp.add(i));
                    let v1 = _mm512_loadu_ps(sp.add(i + 16));
                    let v2 = _mm512_loadu_ps(sp.add(i + 32));
                    let v3 = _mm512_loadu_ps(sp.add(i + 48));
                    let m0 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v0, zero);
                    let m1 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v1, zero);
                    let m2 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v2, zero);
                    let m3 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v3, zero);
                    _mm512_storeu_ps(
                        dp.add(i),
                        _mm512_mask_blend_ps(m0, _mm512_mul_ps(v0, vslope), v0),
                    );
                    _mm512_storeu_ps(
                        dp.add(i + 16),
                        _mm512_mask_blend_ps(m1, _mm512_mul_ps(v1, vslope), v1),
                    );
                    _mm512_storeu_ps(
                        dp.add(i + 32),
                        _mm512_mask_blend_ps(m2, _mm512_mul_ps(v2, vslope), v2),
                    );
                    _mm512_storeu_ps(
                        dp.add(i + 48),
                        _mm512_mask_blend_ps(m3, _mm512_mul_ps(v3, vslope), v3),
                    );
                    i += 64;
                }
                while i + 16 <= len {
                    let v = _mm512_loadu_ps(sp.add(i));
                    let mask = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v, zero);
                    _mm512_storeu_ps(
                        dp.add(i),
                        _mm512_mask_blend_ps(mask, _mm512_mul_ps(v, vslope), v),
                    );
                    i += 16;
                }
                while i < len {
                    *dp.add(i) = leaky_relu_f32_scalar(*sp.add(i), slope as f32);
                    i += 1;
                }
            }
            ActivationKind::Selu { alpha, gamma } => {
                let zero = _mm512_setzero_ps();
                let vg = _mm512_set1_ps(gamma);
                let vga = _mm512_set1_ps(gamma * alpha);
                while i + 32 <= len {
                    let v0 = _mm512_loadu_ps(sp.add(i));
                    let v1 = _mm512_loadu_ps(sp.add(i + 16));
                    let m0 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v0, zero);
                    let m1 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v1, zero);
                    let p0 = _mm512_mul_ps(v0, vg);
                    let p1 = _mm512_mul_ps(v1, vg);
                    let o0 = if m0 != 0xFFFF {
                        _mm512_mask_blend_ps(m0, _mm512_mul_ps(expm1_neg_f32x16(v0), vga), p0)
                    } else {
                        p0
                    };
                    let o1 = if m1 != 0xFFFF {
                        _mm512_mask_blend_ps(m1, _mm512_mul_ps(expm1_neg_f32x16(v1), vga), p1)
                    } else {
                        p1
                    };
                    _mm512_storeu_ps(dp.add(i), o0);
                    _mm512_storeu_ps(dp.add(i + 16), o1);
                    i += 32;
                }
                while i + 16 <= len {
                    let v = _mm512_loadu_ps(sp.add(i));
                    let mask = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v, zero);
                    let pos = _mm512_mul_ps(v, vg);
                    let out = if mask != 0xFFFF {
                        _mm512_mask_blend_ps(mask, _mm512_mul_ps(expm1_neg_f32x16(v), vga), pos)
                    } else {
                        pos
                    };
                    _mm512_storeu_ps(dp.add(i), out);
                    i += 16;
                }
                while i < len {
                    *dp.add(i) = selu_f32_scalar(*sp.add(i), gamma, gamma * alpha);
                    i += 1;
                }
            }
            ActivationKind::Mish => {
                while i + 32 <= len {
                    let v0 = _mm512_loadu_ps(sp.add(i));
                    let v1 = _mm512_loadu_ps(sp.add(i + 16));
                    let o0 = mish_f32x16(v0);
                    let o1 = mish_f32x16(v1);
                    _mm512_storeu_ps(dp.add(i), o0);
                    _mm512_storeu_ps(dp.add(i + 16), o1);
                    i += 32;
                }
                while i + 16 <= len {
                    let v = _mm512_loadu_ps(sp.add(i));
                    _mm512_storeu_ps(dp.add(i), mish_f32x16(v));
                    i += 16;
                }
                while i < len {
                    *dp.add(i) = mish_f32_scalar(*sp.add(i));
                    i += 1;
                }
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn chunk_f32_avx2(
        src: *const f32,
        dst: *mut f32,
        offset: usize,
        len: usize,
        kind: ActivationKind,
    ) {
        let sp = src.add(offset);
        let dp = dst.add(offset);
        let mut i = 0usize;
        match kind {
            ActivationKind::HardSigmoid => {
                let c3 = _mm256_set1_ps(3.0);
                let inv6 = _mm256_set1_ps(1.0 / 6.0);
                let zero = _mm256_setzero_ps();
                let one = _mm256_set1_ps(1.0);
                while i + 32 <= len {
                    let v0 = _mm256_loadu_ps(sp.add(i));
                    let v1 = _mm256_loadu_ps(sp.add(i + 8));
                    let v2 = _mm256_loadu_ps(sp.add(i + 16));
                    let v3 = _mm256_loadu_ps(sp.add(i + 24));
                    let o0 = _mm256_min_ps(
                        one,
                        _mm256_max_ps(zero, _mm256_mul_ps(_mm256_add_ps(v0, c3), inv6)),
                    );
                    let o1 = _mm256_min_ps(
                        one,
                        _mm256_max_ps(zero, _mm256_mul_ps(_mm256_add_ps(v1, c3), inv6)),
                    );
                    let o2 = _mm256_min_ps(
                        one,
                        _mm256_max_ps(zero, _mm256_mul_ps(_mm256_add_ps(v2, c3), inv6)),
                    );
                    let o3 = _mm256_min_ps(
                        one,
                        _mm256_max_ps(zero, _mm256_mul_ps(_mm256_add_ps(v3, c3), inv6)),
                    );
                    _mm256_storeu_ps(dp.add(i), o0);
                    _mm256_storeu_ps(dp.add(i + 8), o1);
                    _mm256_storeu_ps(dp.add(i + 16), o2);
                    _mm256_storeu_ps(dp.add(i + 24), o3);
                    i += 32;
                }
                while i + 8 <= len {
                    let v = _mm256_loadu_ps(sp.add(i));
                    let y = _mm256_mul_ps(_mm256_add_ps(v, c3), inv6);
                    _mm256_storeu_ps(dp.add(i), _mm256_min_ps(one, _mm256_max_ps(zero, y)));
                    i += 8;
                }
                while i < len {
                    *dp.add(i) = hard_sigmoid_f32_scalar(*sp.add(i));
                    i += 1;
                }
            }
            ActivationKind::LeakyRelu(slope) => {
                let zero = _mm256_setzero_ps();
                let vslope = _mm256_set1_ps(slope as f32);
                while i + 32 <= len {
                    let v0 = _mm256_loadu_ps(sp.add(i));
                    let v1 = _mm256_loadu_ps(sp.add(i + 8));
                    let v2 = _mm256_loadu_ps(sp.add(i + 16));
                    let v3 = _mm256_loadu_ps(sp.add(i + 24));
                    let m0 = _mm256_cmp_ps::<_CMP_GT_OQ>(v0, zero);
                    let m1 = _mm256_cmp_ps::<_CMP_GT_OQ>(v1, zero);
                    let m2 = _mm256_cmp_ps::<_CMP_GT_OQ>(v2, zero);
                    let m3 = _mm256_cmp_ps::<_CMP_GT_OQ>(v3, zero);
                    _mm256_storeu_ps(
                        dp.add(i),
                        _mm256_blendv_ps(_mm256_mul_ps(v0, vslope), v0, m0),
                    );
                    _mm256_storeu_ps(
                        dp.add(i + 8),
                        _mm256_blendv_ps(_mm256_mul_ps(v1, vslope), v1, m1),
                    );
                    _mm256_storeu_ps(
                        dp.add(i + 16),
                        _mm256_blendv_ps(_mm256_mul_ps(v2, vslope), v2, m2),
                    );
                    _mm256_storeu_ps(
                        dp.add(i + 24),
                        _mm256_blendv_ps(_mm256_mul_ps(v3, vslope), v3, m3),
                    );
                    i += 32;
                }
                while i + 8 <= len {
                    let v = _mm256_loadu_ps(sp.add(i));
                    let mask = _mm256_cmp_ps::<_CMP_GT_OQ>(v, zero);
                    _mm256_storeu_ps(
                        dp.add(i),
                        _mm256_blendv_ps(_mm256_mul_ps(v, vslope), v, mask),
                    );
                    i += 8;
                }
                while i < len {
                    *dp.add(i) = leaky_relu_f32_scalar(*sp.add(i), slope as f32);
                    i += 1;
                }
            }
            ActivationKind::Selu { alpha, gamma } => {
                let zero = _mm256_setzero_ps();
                let vg = _mm256_set1_ps(gamma);
                let vga = _mm256_set1_ps(gamma * alpha);
                while i + 16 <= len {
                    let v0 = _mm256_loadu_ps(sp.add(i));
                    let v1 = _mm256_loadu_ps(sp.add(i + 8));
                    let m0 = _mm256_cmp_ps::<_CMP_GT_OQ>(v0, zero);
                    let m1 = _mm256_cmp_ps::<_CMP_GT_OQ>(v1, zero);
                    let p0 = _mm256_mul_ps(v0, vg);
                    let p1 = _mm256_mul_ps(v1, vg);
                    let o0 = _mm256_blendv_ps(_mm256_mul_ps(expm1_neg_f32x8(v0), vga), p0, m0);
                    let o1 = _mm256_blendv_ps(_mm256_mul_ps(expm1_neg_f32x8(v1), vga), p1, m1);
                    _mm256_storeu_ps(dp.add(i), o0);
                    _mm256_storeu_ps(dp.add(i + 8), o1);
                    i += 16;
                }
                while i + 8 <= len {
                    let v = _mm256_loadu_ps(sp.add(i));
                    let mask = _mm256_cmp_ps::<_CMP_GT_OQ>(v, zero);
                    let pos = _mm256_mul_ps(v, vg);
                    let neg = _mm256_mul_ps(expm1_neg_f32x8(v), vga);
                    _mm256_storeu_ps(dp.add(i), _mm256_blendv_ps(neg, pos, mask));
                    i += 8;
                }
                while i < len {
                    *dp.add(i) = selu_f32_scalar(*sp.add(i), gamma, gamma * alpha);
                    i += 1;
                }
            }
            ActivationKind::Mish => {
                while i + 16 <= len {
                    let v0 = _mm256_loadu_ps(sp.add(i));
                    let v1 = _mm256_loadu_ps(sp.add(i + 8));
                    let o0 = mish_f32x8(v0);
                    let o1 = mish_f32x8(v1);
                    _mm256_storeu_ps(dp.add(i), o0);
                    _mm256_storeu_ps(dp.add(i + 8), o1);
                    i += 16;
                }
                while i + 8 <= len {
                    let v = _mm256_loadu_ps(sp.add(i));
                    _mm256_storeu_ps(dp.add(i), mish_f32x8(v));
                    i += 8;
                }
                while i < len {
                    *dp.add(i) = mish_f32_scalar(*sp.add(i));
                    i += 1;
                }
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
    pub(super) unsafe fn chunk_half_avx512<H: 'static>(
        src: *const H,
        dst: *mut H,
        offset: usize,
        len: usize,
        kind: ActivationKind,
    ) {
        let sp = src.add(offset);
        let dp = dst.add(offset);
        let is_bf16 = std::any::TypeId::of::<H>() == std::any::TypeId::of::<half::bf16>();
        let load16 = |p: *const H| -> __m512 {
            let raw = _mm256_loadu_si256(p as *const __m256i);
            if is_bf16 {
                _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(raw)))
            } else {
                _mm512_cvtph_ps(raw)
            }
        };
        let store16 = |p: *mut H, out_f32: __m512| {
            let packed = if is_bf16 {
                cvt_f32x16_to_bf16x16_rne(out_f32)
            } else {
                _mm512_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(out_f32)
            };
            _mm256_storeu_si256(p as *mut __m256i, packed);
        };
        let mut i = 0usize;
        match kind {
            ActivationKind::HardSigmoid => {
                let c3 = _mm512_set1_ps(3.0);
                let inv6 = _mm512_set1_ps(1.0 / 6.0);
                let zero = _mm512_setzero_ps();
                let one = _mm512_set1_ps(1.0);
                while i + 64 <= len {
                    let v0 = load16(sp.add(i));
                    let v1 = load16(sp.add(i + 16));
                    let v2 = load16(sp.add(i + 32));
                    let v3 = load16(sp.add(i + 48));
                    let o0 = _mm512_min_ps(
                        one,
                        _mm512_max_ps(zero, _mm512_mul_ps(_mm512_add_ps(v0, c3), inv6)),
                    );
                    let o1 = _mm512_min_ps(
                        one,
                        _mm512_max_ps(zero, _mm512_mul_ps(_mm512_add_ps(v1, c3), inv6)),
                    );
                    let o2 = _mm512_min_ps(
                        one,
                        _mm512_max_ps(zero, _mm512_mul_ps(_mm512_add_ps(v2, c3), inv6)),
                    );
                    let o3 = _mm512_min_ps(
                        one,
                        _mm512_max_ps(zero, _mm512_mul_ps(_mm512_add_ps(v3, c3), inv6)),
                    );
                    store16(dp.add(i), o0);
                    store16(dp.add(i + 16), o1);
                    store16(dp.add(i + 32), o2);
                    store16(dp.add(i + 48), o3);
                    i += 64;
                }
                while i + 16 <= len {
                    let v = load16(sp.add(i));
                    let y = _mm512_mul_ps(_mm512_add_ps(v, c3), inv6);
                    store16(dp.add(i), _mm512_min_ps(one, _mm512_max_ps(zero, y)));
                    i += 16;
                }
            }
            ActivationKind::LeakyRelu(slope) => {
                let zero = _mm512_setzero_ps();
                let vslope = _mm512_set1_ps(slope as f32);
                while i + 64 <= len {
                    let v0 = load16(sp.add(i));
                    let v1 = load16(sp.add(i + 16));
                    let v2 = load16(sp.add(i + 32));
                    let v3 = load16(sp.add(i + 48));
                    let m0 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v0, zero);
                    let m1 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v1, zero);
                    let m2 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v2, zero);
                    let m3 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v3, zero);
                    store16(
                        dp.add(i),
                        _mm512_mask_blend_ps(m0, _mm512_mul_ps(v0, vslope), v0),
                    );
                    store16(
                        dp.add(i + 16),
                        _mm512_mask_blend_ps(m1, _mm512_mul_ps(v1, vslope), v1),
                    );
                    store16(
                        dp.add(i + 32),
                        _mm512_mask_blend_ps(m2, _mm512_mul_ps(v2, vslope), v2),
                    );
                    store16(
                        dp.add(i + 48),
                        _mm512_mask_blend_ps(m3, _mm512_mul_ps(v3, vslope), v3),
                    );
                    i += 64;
                }
                while i + 16 <= len {
                    let v = load16(sp.add(i));
                    let m = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v, zero);
                    store16(
                        dp.add(i),
                        _mm512_mask_blend_ps(m, _mm512_mul_ps(v, vslope), v),
                    );
                    i += 16;
                }
            }
            ActivationKind::Selu { alpha, gamma } => {
                let zero = _mm512_setzero_ps();
                let vg = _mm512_set1_ps(gamma);
                let vga = _mm512_set1_ps(gamma * alpha);
                while i + 32 <= len {
                    let v0 = load16(sp.add(i));
                    let v1 = load16(sp.add(i + 16));
                    let m0 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v0, zero);
                    let m1 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v1, zero);
                    let p0 = _mm512_mul_ps(v0, vg);
                    let p1 = _mm512_mul_ps(v1, vg);
                    let o0 = if m0 != 0xFFFF {
                        _mm512_mask_blend_ps(m0, _mm512_mul_ps(expm1_neg_f32x16(v0), vga), p0)
                    } else {
                        p0
                    };
                    let o1 = if m1 != 0xFFFF {
                        _mm512_mask_blend_ps(m1, _mm512_mul_ps(expm1_neg_f32x16(v1), vga), p1)
                    } else {
                        p1
                    };
                    store16(dp.add(i), o0);
                    store16(dp.add(i + 16), o1);
                    i += 32;
                }
                while i + 16 <= len {
                    let v = load16(sp.add(i));
                    let m = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v, zero);
                    let pos = _mm512_mul_ps(v, vg);
                    let out = if m != 0xFFFF {
                        _mm512_mask_blend_ps(m, _mm512_mul_ps(expm1_neg_f32x16(v), vga), pos)
                    } else {
                        pos
                    };
                    store16(dp.add(i), out);
                    i += 16;
                }
            }
            ActivationKind::Mish => {
                while i + 32 <= len {
                    let v0 = load16(sp.add(i));
                    let v1 = load16(sp.add(i + 16));
                    let o0 = mish_f32x16(v0);
                    let o1 = mish_f32x16(v1);
                    store16(dp.add(i), o0);
                    store16(dp.add(i + 16), o1);
                    i += 32;
                }
                while i + 16 <= len {
                    store16(dp.add(i), mish_f32x16(load16(sp.add(i))));
                    i += 16;
                }
            }
        }
        while i < len {
            let bits = *(sp.add(i) as *const u16);
            let v = if is_bf16 {
                half::bf16::from_bits(bits).to_f32()
            } else {
                half::f16::from_bits(bits).to_f32()
            };
            let r_bits = if is_bf16 {
                half::bf16::from_f32(eval_f32_scalar(v, kind)).to_bits()
            } else {
                half::f16::from_f32(eval_f32_scalar(v, kind)).to_bits()
            };
            *(dp.add(i) as *mut u16) = r_bits;
            i += 1;
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn chunk_half_avx2<H: 'static>(
        src: *const H,
        dst: *mut H,
        offset: usize,
        len: usize,
        kind: ActivationKind,
    ) {
        let sp = src.add(offset);
        let dp = dst.add(offset);
        let is_bf16 = std::any::TypeId::of::<H>() == std::any::TypeId::of::<half::bf16>();
        let load8 = |p: *const H| -> __m256 {
            let raw = _mm_loadu_si128(p as *const __m128i);
            if is_bf16 {
                _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(raw)))
            } else {
                _mm256_cvtph_ps(raw)
            }
        };
        let store8 = |p: *mut H, out_f32: __m256| {
            let packed = if is_bf16 {
                cvt_f32x8_to_bf16x8_rne(out_f32)
            } else {
                _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(out_f32)
            };
            _mm_storeu_si128(p as *mut __m128i, packed);
        };
        let mut i = 0usize;
        match kind {
            ActivationKind::HardSigmoid => {
                let c3 = _mm256_set1_ps(3.0);
                let inv6 = _mm256_set1_ps(1.0 / 6.0);
                let zero = _mm256_setzero_ps();
                let one = _mm256_set1_ps(1.0);
                while i + 16 <= len {
                    let v0 = load8(sp.add(i));
                    let v1 = load8(sp.add(i + 8));
                    let o0 = _mm256_min_ps(
                        one,
                        _mm256_max_ps(zero, _mm256_mul_ps(_mm256_add_ps(v0, c3), inv6)),
                    );
                    let o1 = _mm256_min_ps(
                        one,
                        _mm256_max_ps(zero, _mm256_mul_ps(_mm256_add_ps(v1, c3), inv6)),
                    );
                    store8(dp.add(i), o0);
                    store8(dp.add(i + 8), o1);
                    i += 16;
                }
                while i + 8 <= len {
                    let v = load8(sp.add(i));
                    store8(
                        dp.add(i),
                        _mm256_min_ps(
                            one,
                            _mm256_max_ps(zero, _mm256_mul_ps(_mm256_add_ps(v, c3), inv6)),
                        ),
                    );
                    i += 8;
                }
            }
            ActivationKind::LeakyRelu(slope) => {
                let zero = _mm256_setzero_ps();
                let vslope = _mm256_set1_ps(slope as f32);
                while i + 16 <= len {
                    let v0 = load8(sp.add(i));
                    let v1 = load8(sp.add(i + 8));
                    let m0 = _mm256_cmp_ps::<_CMP_GT_OQ>(v0, zero);
                    let m1 = _mm256_cmp_ps::<_CMP_GT_OQ>(v1, zero);
                    store8(
                        dp.add(i),
                        _mm256_blendv_ps(_mm256_mul_ps(v0, vslope), v0, m0),
                    );
                    store8(
                        dp.add(i + 8),
                        _mm256_blendv_ps(_mm256_mul_ps(v1, vslope), v1, m1),
                    );
                    i += 16;
                }
                while i + 8 <= len {
                    let v = load8(sp.add(i));
                    let m = _mm256_cmp_ps::<_CMP_GT_OQ>(v, zero);
                    store8(dp.add(i), _mm256_blendv_ps(_mm256_mul_ps(v, vslope), v, m));
                    i += 8;
                }
            }
            ActivationKind::Selu { alpha, gamma } => {
                let zero = _mm256_setzero_ps();
                let vg = _mm256_set1_ps(gamma);
                let vga = _mm256_set1_ps(gamma * alpha);
                while i + 8 <= len {
                    let v = load8(sp.add(i));
                    let m = _mm256_cmp_ps::<_CMP_GT_OQ>(v, zero);
                    let pos = _mm256_mul_ps(v, vg);
                    let neg = _mm256_mul_ps(expm1_neg_f32x8(v), vga);
                    store8(dp.add(i), _mm256_blendv_ps(neg, pos, m));
                    i += 8;
                }
            }
            ActivationKind::Mish => {
                while i + 8 <= len {
                    store8(dp.add(i), mish_f32x8(load8(sp.add(i))));
                    i += 8;
                }
            }
        }
        while i < len {
            let bits = *(sp.add(i) as *const u16);
            let v = if is_bf16 {
                half::bf16::from_bits(bits).to_f32()
            } else {
                half::f16::from_bits(bits).to_f32()
            };
            let r_bits = if is_bf16 {
                half::bf16::from_f32(eval_f32_scalar(v, kind)).to_bits()
            } else {
                half::f16::from_f32(eval_f32_scalar(v, kind)).to_bits()
            };
            *(dp.add(i) as *mut u16) = r_bits;
            i += 1;
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn chunk_f64_avx512(
        src: *const f64,
        dst: *mut f64,
        offset: usize,
        len: usize,
        kind: ActivationKind,
    ) {
        let mut i = 0usize;
        match kind {
            ActivationKind::HardSigmoid => {
                let c3 = _mm512_set1_pd(3.0);
                let inv6 = _mm512_set1_pd(1.0 / 6.0);
                let zero = _mm512_setzero_pd();
                let one = _mm512_set1_pd(1.0);
                while i + 8 <= len {
                    let v = _mm512_loadu_pd(src.add(offset + i));
                    let y = _mm512_mul_pd(_mm512_add_pd(v, c3), inv6);
                    _mm512_storeu_pd(
                        dst.add(offset + i),
                        _mm512_min_pd(one, _mm512_max_pd(zero, y)),
                    );
                    i += 8;
                }
                while i < len {
                    *dst.add(offset + i) = hard_sigmoid_f64_scalar(*src.add(offset + i));
                    i += 1;
                }
            }
            ActivationKind::LeakyRelu(slope) => {
                let zero = _mm512_setzero_pd();
                let vslope = _mm512_set1_pd(slope);
                while i + 8 <= len {
                    let v = _mm512_loadu_pd(src.add(offset + i));
                    let mask = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(v, zero);
                    let out = _mm512_mask_blend_pd(mask, _mm512_mul_pd(v, vslope), v);
                    _mm512_storeu_pd(dst.add(offset + i), out);
                    i += 8;
                }
                while i < len {
                    *dst.add(offset + i) = leaky_relu_f64_scalar(*src.add(offset + i), slope);
                    i += 1;
                }
            }
            _ => {
                for j in 0..len {
                    *dst.add(offset + j) = eval_f64_scalar(*src.add(offset + j), kind);
                }
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn chunk_f64_avx2(
        src: *const f64,
        dst: *mut f64,
        offset: usize,
        len: usize,
        kind: ActivationKind,
    ) {
        let mut i = 0usize;
        match kind {
            ActivationKind::HardSigmoid => {
                let c3 = _mm256_set1_pd(3.0);
                let inv6 = _mm256_set1_pd(1.0 / 6.0);
                let zero = _mm256_setzero_pd();
                let one = _mm256_set1_pd(1.0);
                while i + 4 <= len {
                    let v = _mm256_loadu_pd(src.add(offset + i));
                    let y = _mm256_mul_pd(_mm256_add_pd(v, c3), inv6);
                    _mm256_storeu_pd(
                        dst.add(offset + i),
                        _mm256_min_pd(one, _mm256_max_pd(zero, y)),
                    );
                    i += 4;
                }
                while i < len {
                    *dst.add(offset + i) = hard_sigmoid_f64_scalar(*src.add(offset + i));
                    i += 1;
                }
            }
            ActivationKind::LeakyRelu(slope) => {
                let zero = _mm256_setzero_pd();
                let vslope = _mm256_set1_pd(slope);
                while i + 4 <= len {
                    let v = _mm256_loadu_pd(src.add(offset + i));
                    let mask = _mm256_cmp_pd::<_CMP_GT_OQ>(v, zero);
                    let out = _mm256_blendv_pd(_mm256_mul_pd(v, vslope), v, mask);
                    _mm256_storeu_pd(dst.add(offset + i), out);
                    i += 4;
                }
                while i < len {
                    *dst.add(offset + i) = leaky_relu_f64_scalar(*src.add(offset + i), slope);
                    i += 1;
                }
            }
            _ => {
                for j in 0..len {
                    *dst.add(offset + j) = eval_f64_scalar(*src.add(offset + j), kind);
                }
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    unsafe fn dispatch_chunk_typed<T: Copy + Send + Sync + 'static>(
        src: *const T,
        dst: *mut T,
        offset: usize,
        len: usize,
        kind: ActivationKind,
    ) {
        let f = x86_features();
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
            if f.avx512f && f.avx512bw && f.avx512vl {
                chunk_f32_avx512(src as *const f32, dst as *mut f32, offset, len, kind);
            } else if f.avx2 && f.fma {
                chunk_f32_avx2(src as *const f32, dst as *mut f32, offset, len, kind);
            } else {
                for j in 0..len {
                    *dst.add(offset + j) = eval_scalar_typed(*src.add(offset + j), kind);
                }
            }
        } else if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
            if f.avx512f && f.avx512bw && f.avx512vl {
                chunk_f64_avx512(src as *const f64, dst as *mut f64, offset, len, kind);
            } else if f.avx2 {
                chunk_f64_avx2(src as *const f64, dst as *mut f64, offset, len, kind);
            } else {
                for j in 0..len {
                    *dst.add(offset + j) = eval_scalar_typed(*src.add(offset + j), kind);
                }
            }
        } else if std::any::TypeId::of::<T>() == std::any::TypeId::of::<half::f16>()
            || std::any::TypeId::of::<T>() == std::any::TypeId::of::<half::bf16>()
        {
            if f.avx512f && f.avx512bw && f.avx512vl && f.f16c {
                chunk_half_avx512(src, dst, offset, len, kind);
            } else if f.avx2 && f.fma && f.f16c {
                chunk_half_avx2(src, dst, offset, len, kind);
            } else {
                for j in 0..len {
                    let bits = *(src.add(offset + j) as *const u16);
                    let v = if std::any::TypeId::of::<T>() == std::any::TypeId::of::<half::bf16>() {
                        half::bf16::from_bits(bits).to_f32()
                    } else {
                        half::f16::from_bits(bits).to_f32()
                    };
                    let out_bits =
                        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<half::bf16>() {
                            half::bf16::from_f32(eval_f32_scalar(v, kind)).to_bits()
                        } else {
                            half::f16::from_f32(eval_f32_scalar(v, kind)).to_bits()
                        };
                    *(dst.add(offset + j) as *mut u16) = out_bits;
                }
            }
        } else {
            unreachable!("activation_simd only instantiated for f32/f64/f16/bf16")
        }
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    unsafe fn dispatch_chunk_typed<T: Copy + Send + Sync + 'static>(
        src: *const T,
        dst: *mut T,
        offset: usize,
        len: usize,
        kind: ActivationKind,
    ) {
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
            for j in 0..len {
                *dst.add(offset + j) = eval_f32_scalar(*src.add(offset + j), kind);
            }
        } else if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
            for j in 0..len {
                *dst.add(offset + j) = eval_f64_scalar(*src.add(offset + j), kind);
            }
        } else if std::any::TypeId::of::<T>() == std::any::TypeId::of::<half::f16>()
            || std::any::TypeId::of::<T>() == std::any::TypeId::of::<half::bf16>()
        {
            for j in 0..len {
                let bits = *(src.add(offset + j) as *const u16);
                let v = if std::any::TypeId::of::<T>() == std::any::TypeId::of::<half::bf16>() {
                    half::bf16::from_bits(bits).to_f32()
                } else {
                    half::f16::from_bits(bits).to_f32()
                };
                let out_bits =
                    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<half::bf16>() {
                        half::bf16::from_f32(eval_f32_scalar(v, kind)).to_bits()
                    } else {
                        half::f16::from_f32(eval_f32_scalar(v, kind)).to_bits()
                    };
                *(dst.add(offset + j) as *mut u16) = out_bits;
            }
        } else {
            unreachable!("activation_simd only instantiated for f32/f64/f16/bf16")
        }
    }

    #[inline]
    unsafe fn eval_scalar_typed<T: Copy + 'static>(v: T, kind: ActivationKind) -> T {
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
            let x = *(std::ptr::addr_of!(v) as *const f32);
            let y = eval_f32_scalar(x, kind);
            *(std::ptr::addr_of!(y) as *const T)
        } else if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
            let x = *(std::ptr::addr_of!(v) as *const f64);
            let y = eval_f64_scalar(x, kind);
            *(std::ptr::addr_of!(y) as *const T)
        } else if std::any::TypeId::of::<T>() == std::any::TypeId::of::<half::f16>() {
            let x = *(std::ptr::addr_of!(v) as *const half::f16);
            let y = half::f16::from_f32(eval_f32_scalar(x.to_f32(), kind));
            *(std::ptr::addr_of!(y) as *const T)
        } else if std::any::TypeId::of::<T>() == std::any::TypeId::of::<half::bf16>() {
            let x = *(std::ptr::addr_of!(v) as *const half::bf16);
            let y = half::bf16::from_f32(eval_f32_scalar(x.to_f32(), kind));
            *(std::ptr::addr_of!(y) as *const T)
        } else {
            unreachable!("activation_simd only instantiated for f32/f64/f16/bf16")
        }
    }

    fn eval_unary_strided<T: Copy + Send + Sync + 'static>(
        src: &[T],
        layout: &Layout,
        kind: ActivationKind,
    ) -> Vec<T> {
        let el_count = layout.shape().elem_count();
        if el_count == 0 {
            return Vec::new();
        }
        let total_bytes = el_count * std::mem::size_of::<T>();
        if let Some((o1, o2)) = layout.contiguous_offsets() {
            let src_slice = &src[o1..o2];
            let mut dst = alloc_uninit_vec::<T>(el_count);
            let run_chunk = |offset: usize, out_chunk: &mut [T]| unsafe {
                dispatch_chunk_typed(
                    src_slice.as_ptr().add(offset),
                    out_chunk.as_mut_ptr(),
                    0,
                    out_chunk.len(),
                    kind,
                );
            };
            if total_bytes >= PAR_MIN_BYTES {
                let min_chunk_elems = (MIN_CHUNK_BYTES / std::mem::size_of::<T>()).max(1);
                par_split_mut(&mut dst, 0, min_chunk_elems, &run_chunk);
            } else {
                run_chunk(0, &mut dst);
            }
            return dst;
        }

        let dims = layout.dims();
        let strides = layout.stride();
        let base_off = layout.start_offset();
        let mut dst = alloc_uninit_vec::<T>(el_count);
        let src_addr = src.as_ptr() as usize;

        if dims.len() == 2 {
            let (rows, cols) = (dims[0], dims[1]);
            let (s0, s1) = (strides[0], strides[1]);
            let run_2d = |row_start: usize, row_end: usize, out_chunk: &mut [T]| {
                let src_ptr = src_addr as *const T;
                let dst_base = out_chunk.as_mut_ptr();
                if s1 == 1 && cols > 0 {
                    for r in row_start..row_end {
                        let row_src = unsafe { src_ptr.add(base_off + r * s0) };
                        let row_dst = unsafe { dst_base.add((r - row_start) * cols) };
                        unsafe { dispatch_chunk_typed(row_src, row_dst, 0, cols, kind) };
                    }
                    return;
                }
                if s0 == 1 && s1 > 1 {
                    // Cache-friendly 16x16 tiling for transposed 2D tensors (e.g. `.t()`).
                    const TILE: usize = 16;
                    let mut r0 = row_start;
                    while r0 < row_end {
                        let r_hi = (r0 + TILE).min(row_end);
                        let mut c0 = 0usize;
                        while c0 < cols {
                            let c_hi = (c0 + TILE).min(cols);
                            for r in r0..r_hi {
                                let src_col = base_off + c0 * s1 + r;
                                let dst_row = unsafe { dst_base.add((r - row_start) * cols + c0) };
                                for c in 0..(c_hi - c0) {
                                    unsafe {
                                        *dst_row.add(c) =
                                            eval_scalar_typed(*src_ptr.add(src_col + c * s1), kind);
                                    }
                                }
                            }
                            c0 = c_hi;
                        }
                        r0 = r_hi;
                    }
                    return;
                }
                for r in row_start..row_end {
                    let row_base = base_off + r * s0;
                    let dst_row = unsafe { dst_base.add((r - row_start) * cols) };
                    for c in 0..cols {
                        unsafe {
                            *dst_row.add(c) =
                                eval_scalar_typed(*src_ptr.add(row_base + c * s1), kind);
                        }
                    }
                }
            };
            if total_bytes >= PAR_MIN_BYTES && rows >= 2 {
                let row_bytes = cols * std::mem::size_of::<T>();
                let min_rows = (MIN_CHUNK_BYTES / row_bytes.max(1)).max(1);
                par_split_mut(&mut dst, 0, min_rows * cols, &|off, chunk| {
                    let r0 = off / cols;
                    let r1 = r0 + chunk.len() / cols;
                    run_2d(r0, r1, chunk);
                });
            } else {
                run_2d(0, rows, &mut dst);
            }
            return dst;
        }

        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src_addr as *const T;
        let mut idx = [0usize; 8];
        let mut heap_idx = if dims.len() > 8 {
            vec![0usize; dims.len()]
        } else {
            Vec::new()
        };
        let mut src_off = base_off;
        let rank = dims.len();
        for out_i in 0..el_count {
            unsafe {
                *dst_ptr.add(out_i) = eval_scalar_typed(*src_ptr.add(src_off), kind);
            }
            let idx_slice: &mut [usize] = if rank <= 8 {
                &mut idx[..rank]
            } else {
                &mut heap_idx
            };
            for d in (0..rank).rev() {
                idx_slice[d] += 1;
                if idx_slice[d] < dims[d] {
                    src_off += strides[d];
                    break;
                }
                src_off -= (dims[d] - 1) * strides[d];
                idx_slice[d] = 0;
            }
        }
        dst
    }

    impl candle::CustomOp1 for HardSigmoid {
        fn name(&self) -> &'static str {
            "hard-sigmoid"
        }

        fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
            let out = match storage {
                CpuStorage::BF16(s) => {
                    CpuStorage::BF16(eval_unary_strided(s, layout, ActivationKind::HardSigmoid))
                }
                CpuStorage::F16(s) => {
                    CpuStorage::F16(eval_unary_strided(s, layout, ActivationKind::HardSigmoid))
                }
                CpuStorage::F32(s) => {
                    CpuStorage::F32(eval_unary_strided(s, layout, ActivationKind::HardSigmoid))
                }
                CpuStorage::F64(s) => {
                    CpuStorage::F64(eval_unary_strided(s, layout, ActivationKind::HardSigmoid))
                }
                _ => {
                    return Err(candle::Error::UnsupportedDTypeForOp(
                        storage.dtype(),
                        self.name(),
                    ))
                }
            };
            Ok((out, layout.shape().clone()))
        }

        fn bwd(&self, arg: &Tensor, _res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
            // d/dx hard_sigmoid(x) = 1/6 for -3 < x < 3, 0 otherwise.
            let mask = arg
                .gt(-3.0)?
                .mul(&arg.lt(3.0)?)?
                .to_dtype(grad_res.dtype())?;
            let grad = (grad_res * (1.0 / 6.0))?.mul(&mask)?;
            Ok(Some(grad))
        }
    }

    impl candle::CustomOp1 for LeakyRelu {
        fn name(&self) -> &'static str {
            "leaky-relu"
        }

        fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
            let kind = ActivationKind::LeakyRelu(self.negative_slope);
            let out = match storage {
                CpuStorage::BF16(s) => CpuStorage::BF16(eval_unary_strided(s, layout, kind)),
                CpuStorage::F16(s) => CpuStorage::F16(eval_unary_strided(s, layout, kind)),
                CpuStorage::F32(s) => CpuStorage::F32(eval_unary_strided(s, layout, kind)),
                CpuStorage::F64(s) => CpuStorage::F64(eval_unary_strided(s, layout, kind)),
                _ => {
                    return Err(candle::Error::UnsupportedDTypeForOp(
                        storage.dtype(),
                        self.name(),
                    ))
                }
            };
            Ok((out, layout.shape().clone()))
        }

        fn bwd(&self, arg: &Tensor, _res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
            let mask = arg.gt(0.0)?;
            let pos = grad_res.ones_like()?;
            let neg = Tensor::full(self.negative_slope, arg.dims(), arg.device())?
                .to_dtype(grad_res.dtype())?;
            let grad = mask.where_cond(&pos, &neg)?.mul(grad_res)?;
            Ok(Some(grad))
        }
    }

    impl candle::CustomOp1 for Mish {
        fn name(&self) -> &'static str {
            "mish"
        }

        fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
            let out = match storage {
                CpuStorage::BF16(s) => {
                    CpuStorage::BF16(eval_unary_strided(s, layout, ActivationKind::Mish))
                }
                CpuStorage::F16(s) => {
                    CpuStorage::F16(eval_unary_strided(s, layout, ActivationKind::Mish))
                }
                CpuStorage::F32(s) => {
                    CpuStorage::F32(eval_unary_strided(s, layout, ActivationKind::Mish))
                }
                CpuStorage::F64(s) => {
                    CpuStorage::F64(eval_unary_strided(s, layout, ActivationKind::Mish))
                }
                _ => {
                    return Err(candle::Error::UnsupportedDTypeForOp(
                        storage.dtype(),
                        self.name(),
                    ))
                }
            };
            Ok((out, layout.shape().clone()))
        }

        fn bwd(&self, arg: &Tensor, _res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
            // mish(x) = x * tanh(sp(x)), sp(x) = softplus(x)
            // d/dx mish(x) = tanh(sp) + x * (1 - tanh^2(sp)) * sigmoid(x)
            let x = arg.to_dtype(DType::F32)?;
            let abs_x = x.abs()?;
            let exp_neg_abs = abs_x.neg()?.exp()?;
            let sp = x.relu()?.add(&(&exp_neg_abs + 1.0)?.log()?)?;
            let th = sp.tanh()?;
            let sig_pos = (&exp_neg_abs + 1.0)?.recip()?;
            let sig_neg = sig_pos.affine(-1.0, 1.0)?;
            let sig = x.ge(0.0)?.where_cond(&sig_pos, &sig_neg)?;
            let sech2 = th.sqr()?.affine(-1.0, 1.0)?;
            let d_mish = (&th + &x.mul(&sech2)?.mul(&sig)?)?;
            let grad = grad_res.mul(&d_mish.to_dtype(grad_res.dtype())?)?;
            Ok(Some(grad))
        }
    }

    impl candle::CustomOp1 for Selu {
        fn name(&self) -> &'static str {
            "selu"
        }

        fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
            let kind = ActivationKind::Selu {
                alpha: self.alpha,
                gamma: self.gamma,
            };
            let out = match storage {
                CpuStorage::BF16(s) => CpuStorage::BF16(eval_unary_strided(s, layout, kind)),
                CpuStorage::F16(s) => CpuStorage::F16(eval_unary_strided(s, layout, kind)),
                CpuStorage::F32(s) => CpuStorage::F32(eval_unary_strided(s, layout, kind)),
                CpuStorage::F64(s) => CpuStorage::F64(eval_unary_strided(s, layout, kind)),
                _ => {
                    return Err(candle::Error::UnsupportedDTypeForOp(
                        storage.dtype(),
                        self.name(),
                    ))
                }
            };
            Ok((out, layout.shape().clone()))
        }

        fn bwd(&self, arg: &Tensor, _res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
            let mask = arg.gt(0.0)?;
            let x = arg.to_dtype(DType::F32)?;
            let gamma = self.gamma;
            let ga = self.gamma * self.alpha;
            let neg_d = (x.exp()? * ga as f64)?;
            let pos_d = x.ones_like()?.affine(gamma as f64, 0.0)?;
            let d_selu = mask.where_cond(&pos_d, &neg_d)?;
            let grad = grad_res.mul(&d_selu.to_dtype(grad_res.dtype())?)?;
            Ok(Some(grad))
        }
    }
}

// https://pytorch.org/docs/stable/generated/torch.nn.ReplicationPad2d.html
pub fn replication_pad2d(xs: &Tensor, pad: usize) -> Result<Tensor> {
    match pad {
        0 => Ok(xs.clone()),
        1 => {
            let (_b_size, _c, h, w) = xs.dims4()?;
            let (first, last) = (xs.narrow(3, 0, 1)?, xs.narrow(3, w - 1, 1)?);
            let xs = Tensor::cat(&[&first, xs, &last], 3)?;
            let (first, last) = (xs.narrow(2, 0, 1)?, xs.narrow(2, h - 1, 1)?);
            Tensor::cat(&[&first, &xs, &last], 2)
        }
        n => candle::bail!("replication-pad with a size of {n} is not supported"),
    }
}

#[derive(Clone, Debug)]
pub struct Identity;

impl Identity {
    pub fn new() -> Identity {
        Self
    }
}

impl Default for Identity {
    fn default() -> Self {
        Self
    }
}

impl Module for Identity {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        Ok(xs.clone())
    }
}

#[allow(dead_code)]
struct Sdpa {
    scale: f32,
    softcapping: f32,
    mask: Option<Tensor>,
    do_causal: bool,
}

impl candle::CustomOp3 for Sdpa {
    fn name(&self) -> &'static str {
        "metal-sdpa"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle::bail!("SDPA has no cpu impl")
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        q: &candle::MetalStorage,
        q_l: &Layout,
        k: &candle::MetalStorage,
        k_l: &Layout,
        v: &candle::MetalStorage,
        v_l: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        use candle_metal_kernels::SdpaDType;

        let device = q.device();

        let out_dims = vec![q_l.dim(0)?, q_l.dim(1)?, q_l.dim(2)?, v_l.dim(3)?];
        let elem_count: usize = out_dims.iter().product();
        let out_shape = Shape::from_dims(&out_dims);
        let out_layout = Layout::contiguous(out_shape.clone());

        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, q.dtype())
            .with_label("sdpa_o")
            .build()?;

        // q,k must have matching emb dim
        if q_l.dim(D::Minus1)? != k_l.dim(D::Minus1)? {
            candle::bail!("`q` and `k` last dims must match");
        }

        // k,v must have matching n kv heads
        if v_l.dim(D::Minus(3))? != k_l.dim(D::Minus(3))? {
            candle::bail!("`k` and `v` head dims must match");
        }

        // n_heads % n_kv_heads == 0; n_heads >= 1, n_kv_heads >= 1.
        if q_l.dim(D::Minus(3))? % k_l.dim(D::Minus(3))? != 0 {
            candle::bail!("query `n_heads` must be a multiple of `n_kv_heads`");
        }

        let k_head = k_l.dim(D::Minus1)?;
        let q_head = q_l.dim(D::Minus1)?;
        let q_seq = q_l.dim(2)?;
        let k_seq = k_l.dim(2)?;

        let mut implementation_supports_use_case = q_head == k_head;
        let supported_head_dim = q_head == 32
            || q_head == 64
            || q_head == 72
            || q_head == 80
            || q_head == 96
            || q_head == 128
            || q_head == 256
            || q_head == 512;

        let supports_sdpa_full_mask = self.mask.is_none() || q_seq <= k_seq;
        // F32 full attention at head_dim=512 exceeds 32KB Metal threadgroup memory
        let supports_sdpa_full_dtype = !(q_head == 512 && q.dtype() == DType::F32);
        let supports_sdpa_full =
            q_seq > 1 && supported_head_dim && supports_sdpa_full_mask && supports_sdpa_full_dtype;
        let supports_sdpa_vector = q_seq == 1 && supported_head_dim && q_seq <= k_seq;

        implementation_supports_use_case &= supports_sdpa_full || supports_sdpa_vector;

        if !supported_head_dim {
            candle::bail!(
                "Meta SDPA does not support q head dim {q_head}: q dims {:?}, k dims {:?}, v dims {:?}.",
                q_l.dims(),
                k_l.dims(),
                v_l.dims()
            );
        }
        if !implementation_supports_use_case {
            candle::bail!(
                "Meta SDPA does not support q dims {:?}, k dims {:?}, v dims {:?}.",
                q_l.dims(),
                k_l.dims(),
                v_l.dims()
            );
        }

        for t in [k.dtype(), v.dtype()] {
            if q.dtype() != t {
                candle::bail!("all q, k, v dtypes must match.");
            }
        }

        let itype = match q.dtype() {
            DType::BF16 => SdpaDType::BF16,
            DType::F16 => SdpaDType::F16,
            DType::F32 => SdpaDType::F32,
            other => candle::bail!("unsupported sdpa type {other:?}"),
        };

        let encoder = q.device().command_encoder()?;
        if supports_sdpa_vector {
            // Route to the 2 pass fused attention if the k seqlen is large.
            // https://github.com/ml-explore/mlx/pull/1597
            const TWO_PASS_K_THRESHOLD: usize = 1024;
            if k_seq >= TWO_PASS_K_THRESHOLD {
                let mut intermediate_shape = [
                    &out_dims[0..out_dims.len() - 2],
                    &[candle_metal_kernels::SDPA_2PASS_BLOCKS],
                    &[out_dims[out_dims.len() - 1]],
                ]
                .concat();
                let intermediate = device
                    .new_buffer_builder()
                    .with_size_for(intermediate_shape.iter().product::<usize>(), DType::F32)
                    .with_label("sdpa_2pass_intermediate")
                    .build()?;
                let _ = intermediate_shape.pop().unwrap();
                let sums = device
                    .new_buffer_builder()
                    .with_size_for(intermediate_shape.iter().product::<usize>(), DType::F32)
                    .with_label("sdpa_2pass_sums")
                    .build()?;
                let maxs = device
                    .new_buffer_builder()
                    .with_size_for(intermediate_shape.iter().product::<usize>(), DType::F32)
                    .with_label("sdpa_2pass_maxs")
                    .build()?;

                encoder.set_label("vector_attention");
                candle_metal_kernels::call_sdpa_vector_2pass(
                    q.device().device(),
                    &encoder,
                    q.device().kernels(),
                    q_l.start_offset() * q.dtype().size_in_bytes(),
                    q_l.dims(),
                    q.buffer(),
                    k_l.start_offset() * k.dtype().size_in_bytes(),
                    k_l.dims(),
                    k_l.stride(),
                    k.buffer(),
                    v_l.start_offset() * v.dtype().size_in_bytes(),
                    v_l.stride(),
                    v.buffer(),
                    &output,
                    &intermediate,
                    &sums,
                    &maxs,
                    self.scale,
                    self.softcapping,
                    itype,
                )
                .map_err(candle::Error::wrap)?;
            } else {
                encoder.set_label("vector_attention");
                candle_metal_kernels::call_sdpa_vector(
                    q.device().device(),
                    &encoder,
                    q.device().kernels(),
                    q_l.start_offset() * q.dtype().size_in_bytes(),
                    q_l.dims(),
                    q.buffer(),
                    k_l.start_offset() * k.dtype().size_in_bytes(),
                    k_l.dims(),
                    k_l.stride(),
                    k.buffer(),
                    v_l.start_offset() * v.dtype().size_in_bytes(),
                    v_l.stride(),
                    v.buffer(),
                    &output,
                    self.scale,
                    self.softcapping,
                    itype,
                )
                .map_err(candle::Error::wrap)?;
            }
        } else if supports_sdpa_full {
            encoder.set_label("full_attention");
            if self.softcapping != 1. {
                candle::bail!("SDPA full requires softcapping to be disabled (1.0)");
            }

            let mask_s_l = self.mask.as_ref().map(|m| m.storage_and_layout());

            let (mask_type, mask_buffer, mask_strides) = if let Some(mask) = &self.mask {
                let (mask_s, mask_l) = mask_s_l.as_ref().unwrap();

                let mask_buffer = match &**mask_s {
                    candle::Storage::Metal(m) => m.buffer(),
                    _ => candle::bail!("Expected metal device for mask"),
                };

                let mask_type = match mask.dtype() {
                    DType::BF16 => SdpaDType::BF16,
                    DType::F16 => SdpaDType::F16,
                    DType::F32 => SdpaDType::F32,
                    other => candle::bail!("unsupported sdpa type {other:?}"),
                };
                if mask_type != itype {
                    candle::bail!("Mask type {mask_type:?} must match q type {itype:?}");
                }

                if mask_l.dims() != [q_l.dim(0)?, q_l.dim(1)?, q_l.dim(2)?, k_seq] {
                    candle::bail!(
                        "Mask shape must be {:?} (bs, qheads, qseq, kseq), got {:?}",
                        [q_l.dim(0)?, q_head, q_l.dim(2)?, k_seq],
                        mask_l.dims()
                    );
                }

                (
                    Some(mask_type),
                    Some(mask_buffer),
                    Some(mask_l.stride().to_vec()),
                )
            } else {
                (None, None, None)
            };

            candle_metal_kernels::call_sdpa_full(
                q.device().device(),
                &encoder,
                q.device().kernels(),
                q_l.start_offset() * q.dtype().size_in_bytes(),
                q_l.dims(),
                q_l.stride(),
                q.buffer(),
                k_l.start_offset() * k.dtype().size_in_bytes(),
                k_l.dims(),
                k_l.stride(),
                k.buffer(),
                v_l.start_offset() * v.dtype().size_in_bytes(),
                v.buffer(),
                v_l.stride(),
                mask_type,
                mask_buffer,
                mask_strides.as_deref(),
                &output,
                out_layout.stride(),
                self.scale,
                self.do_causal,
                itype,
            )
            .map_err(candle::Error::wrap)?;
        } else {
            candle::bail!("must be vector or full sdpa kernel");
        }

        let newstorage = candle::MetalStorage::new(output, device.clone(), elem_count, q.dtype());
        Ok((newstorage, out_shape))
    }
}

/// Scaled dot product attention with a fused kernel.
///
/// Computes softmax(qk^T*scale)v.
///
/// **Inputs shapes:**
/// - `q`: (bs, qhead, seq, hidden)
/// - `k`: (bs, kv_head, kv_seq, hidden)
/// - `k`: (bs, kv_head, kv_seq, v_hidden)
/// - `mask`: (bs, qhead, seq, kv_seq)
/// - `do_causal`: Apply causal masking. If this is true, the mask does not need to be provided.
/// - `scale` is applied before softmax.
/// - If `softcapping` != 1.0:
///      - Computation is: softmax(tanh(qk^T*scale/cap)*cap)v
///
/// **Output shape:** (bs, qhead, seq, v_hidden)
///
/// Note: For Grouped Query Attention and Multi-Query Attention, the k and v inputs should not be pre-tiled to match q.
///
/// ## On Metal:
/// - If `seq` == 1:
///     - Use a vectorized kernel
///     - Supports `seq` != `kv_seq` (cross attn. support)
///     - Supports GQA when `qhead` is a multiple of `kv_head`
/// - Otherwise:
///     - Masking is supported
///     - Supports `seq` != `kv_seq` (cross attn. support)
///     - Supports GQA when `qhead` is a multiple of `kv_head`
///     - Softcapping is not supported.
pub fn sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    do_causal: bool,
    scale: f32,
    softcapping: f32,
) -> Result<Tensor> {
    q.apply_op3_no_bwd(
        k,
        v,
        &Sdpa {
            scale,
            softcapping,
            mask: mask.cloned(),
            do_causal,
        },
    )
}

#[cfg(test)]
mod activation_tests {
    use super::*;
    use candle::test_utils::to_vec0_round;

    fn assert_close(a: &[f32], b: &[f32], tol: f32, ctx: &str) {
        assert_eq!(a.len(), b.len(), "{ctx}: len mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            if x.is_nan() && y.is_nan() {
                continue;
            }
            assert!(
                (x - y).abs() <= tol,
                "{ctx}: mismatch at {i}: got {x}, expected {y} (diff={}, tol={tol})",
                (x - y).abs()
            );
        }
    }

    #[test]
    fn test_activations_f32_f64_f16_bf16_accuracy() -> Result<()> {
        let dev = candle::Device::Cpu;
        let vals: Vec<f32> = vec![
            -100.0, -88.0, -50.0, -18.0, -16.23, -10.0, -3.0, -1.5, -1e-4, -0.0, 0.0, 1e-4, 0.5,
            1.5, 3.0, 9.5, 10.0, 20.0, 50.0, 100.0, 0.25, -0.25, -0.5, 0.75, -2.5, 4.0, -4.0, 7.5,
            -7.5, 1.0, -1.0, 2.0, -2.0,
        ];
        let n = vals.len();

        // f32 vs f64 reference
        let x32 = Tensor::from_vec(vals.clone(), &[n], &dev)?;
        let x64 = Tensor::from_vec(
            vals.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &[n],
            &dev,
        )?;

        let hs32 = hard_sigmoid(&x32)?.to_vec1::<f32>()?;
        let hs_ref: Vec<f32> = vals
            .iter()
            .map(|&v| (((v as f64) + 3.0) / 6.0).clamp(0.0, 1.0) as f32)
            .collect();
        assert_close(&hs32, &hs_ref, 1e-6, "hard_sigmoid f32");

        let lr32 = leaky_relu(&x32, 0.2)?.to_vec1::<f32>()?;
        let lr_ref: Vec<f32> = vals
            .iter()
            .map(|&v| if v > 0.0 { v } else { v * 0.2f32 })
            .collect();
        assert_close(&lr32, &lr_ref, 1e-6, "leaky_relu f32");

        let alpha = 1.673_263_2f32;
        let gamma = 1.050_701f32;
        let selu32 = selu(&x32, alpha, gamma)?.to_vec1::<f32>()?;
        let selu_ref: Vec<f32> = vals
            .iter()
            .map(|&v| {
                let v64 = v as f64;
                (if v64 > 0.0 {
                    (gamma as f64) * v64
                } else {
                    (gamma as f64) * (alpha as f64) * v64.exp_m1()
                }) as f32
            })
            .collect();
        assert_close(&selu32, &selu_ref, 2e-6, "selu f32");

        let mish32 = mish(&x32)?.to_vec1::<f32>()?;
        let mish_ref: Vec<f32> = vals
            .iter()
            .map(|&v| {
                let v64 = v as f64;
                let sp = v64.max(0.0) + (-v64.abs()).exp().ln_1p();
                (v64 * sp.tanh()) as f32
            })
            .collect();
        assert_close(&mish32, &mish_ref, 2e-6, "mish f32");

        // f64 exact
        let hs64 = hard_sigmoid(&x64)?.to_vec1::<f64>()?;
        for (i, &v) in vals.iter().enumerate() {
            let e = ((v as f64) + 3.0) / 6.0;
            let e = e.clamp(0.0, 1.0);
            assert!((hs64[i] - e).abs() < 1e-14);
        }
        let selu64 = selu(&x64, alpha, gamma)?.to_vec1::<f64>()?;
        let mish64 = mish(&x64)?.to_vec1::<f64>()?;
        for (i, &v) in vals.iter().enumerate() {
            let v64 = v as f64;
            let es = if v64 > 0.0 {
                (gamma as f64) * v64
            } else {
                (gamma as f64) * (alpha as f64) * v64.exp_m1()
            };
            assert!((selu64[i] - es).abs() < 1e-13);
            let sp = v64.max(0.0) + (-v64.abs()).exp().ln_1p();
            let em = v64 * sp.tanh();
            assert!((mish64[i] - em).abs() < 1e-13);
        }

        // f16 and bf16 (including selu which previously errored on half/bf16/f64)
        for dt in [DType::F16, DType::BF16] {
            let x_low = x32.to_dtype(dt)?;
            let quantize = |v: f32| -> f32 {
                if dt == DType::F16 {
                    half::f16::from_f32(v).to_f32()
                } else {
                    half::bf16::from_f32(v).to_f32()
                }
            };
            let hs_low = hard_sigmoid(&x_low)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            let lr_low = leaky_relu(&x_low, 0.2)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            let selu_low = selu(&x_low, alpha, gamma)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            let mish_low = mish(&x_low)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
            let lr_ref_q: Vec<f32> = vals
                .iter()
                .map(|&v| {
                    let xq = quantize(v);
                    quantize(if xq > 0.0 { xq } else { xq * 0.2f32 })
                })
                .collect();
            let hs_ref_q: Vec<f32> = hs_ref.iter().map(|&v| quantize(v)).collect();
            let selu_ref_q: Vec<f32> = selu_ref.iter().map(|&v| quantize(v)).collect();
            let mish_ref_q: Vec<f32> = mish_ref.iter().map(|&v| quantize(v)).collect();
            let tol = if dt == DType::F16 { 2e-3 } else { 2e-2 };
            assert_close(&hs_low, &hs_ref_q, tol, &format!("hard_sigmoid {dt:?}"));
            assert_close(&lr_low, &lr_ref_q, tol, &format!("leaky_relu {dt:?}"));
            assert_close(&selu_low, &selu_ref_q, tol * 2.0, &format!("selu {dt:?}"));
            assert_close(&mish_low, &mish_ref_q, tol * 2.0, &format!("mish {dt:?}"));
        }
        Ok(())
    }

    #[test]
    fn test_activations_special_values_and_empty() -> Result<()> {
        let dev = candle::Device::Cpu;
        let vals = vec![
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            0.0,
            -3.0,
            3.0,
        ];
        let n = vals.len();
        let x = Tensor::from_vec(vals, &[n], &dev)?;

        let hs = hard_sigmoid(&x)?.to_vec1::<f32>()?;
        assert!(hs[0].is_nan());
        assert_eq!(hs[1], 1.0);
        assert_eq!(hs[2], 0.0);
        assert_eq!(hs[5], 0.0);
        assert!((hs[6] - 1.0).abs() < 1e-6);

        let lr = leaky_relu(&x, 0.2)?.to_vec1::<f32>()?;
        assert!(lr[0].is_nan());
        assert!(lr[1].is_infinite() && lr[1] > 0.0);
        assert!(lr[2].is_infinite() && lr[2] < 0.0);

        let ms = mish(&x)?.to_vec1::<f32>()?;
        assert!(ms[0].is_nan());
        assert!(ms[1].is_infinite() && ms[1] > 0.0);
        assert!(ms[2].is_nan()); // -inf * 0.0 = NaN

        let sl = selu(&x, 1.673_263_2, 1.050_701)?.to_vec1::<f32>()?;
        assert!(sl[0].is_nan());
        assert!(sl[1].is_infinite() && sl[1] > 0.0);
        assert!((sl[2] - (-1.758_099_3)).abs() < 1e-5);

        // Empty tensors
        let empty = Tensor::from_vec(Vec::<f32>::new(), &[2, 0, 3], &dev)?;
        assert_eq!(hard_sigmoid(&empty)?.dims(), &[2, 0, 3]);
        assert_eq!(leaky_relu(&empty, 0.1)?.dims(), &[2, 0, 3]);
        assert_eq!(mish(&empty)?.dims(), &[2, 0, 3]);
        assert_eq!(selu(&empty, 1.673_263_2, 1.050_701)?.dims(), &[2, 0, 3]);

        // Large parallel-path test (>= 2 MiB) with non-power-of-two length
        let large_n = 700_001usize; // ~2.8 MiB
        let large_vals: Vec<f32> = (0..large_n)
            .map(|i| ((i % 2001) as f32 - 1000.0) * 0.01)
            .collect();
        let x_large = Tensor::from_vec(large_vals.clone(), &[large_n], &dev)?;
        let hs_large = hard_sigmoid(&x_large)?.to_vec1::<f32>()?;
        let lr_large = leaky_relu(&x_large, 0.2)?.to_vec1::<f32>()?;
        let sl_large = selu(&x_large, 1.673_263_2, 1.050_701)?.to_vec1::<f32>()?;
        let ms_large = mish(&x_large)?.to_vec1::<f32>()?;
        for &idx in &[
            0,
            1,
            131_071,
            131_072,
            262_143,
            262_144,
            524_288,
            large_n - 1,
        ] {
            let v = large_vals[idx];
            assert_eq!(
                hs_large[idx],
                activation_simd::eval_f32_scalar(v, activation_simd::ActivationKind::HardSigmoid)
            );
            assert_eq!(
                lr_large[idx],
                activation_simd::eval_f32_scalar(
                    v,
                    activation_simd::ActivationKind::LeakyRelu(0.2)
                )
            );
            assert!(
                (sl_large[idx]
                    - activation_simd::eval_f32_scalar(
                        v,
                        activation_simd::ActivationKind::Selu {
                            alpha: 1.673_263_2,
                            gamma: 1.050_701
                        }
                    ))
                .abs()
                    <= 2e-6
            );
            assert!(
                (ms_large[idx]
                    - activation_simd::eval_f32_scalar(v, activation_simd::ActivationKind::Mish))
                .abs()
                    <= 2e-6
            );
        }
        Ok(())
    }

    #[test]
    fn test_activations_strided_and_transposed() -> Result<()> {
        let dev = candle::Device::Cpu;
        let data: Vec<f32> = (0..120).map(|i| (i as f32 - 60.0) * 0.1).collect();

        // 2D transposed (.t())
        let base2d = Tensor::from_vec(data.clone(), &[10, 12], &dev)?;
        let tr = base2d.t()?; // (12, 10), non-contiguous
        let tr_c = tr.contiguous()?;
        for (a, b) in [
            (hard_sigmoid(&tr)?, hard_sigmoid(&tr_c)?),
            (leaky_relu(&tr, 0.2)?, leaky_relu(&tr_c, 0.2)?),
            (mish(&tr)?, mish(&tr_c)?),
            (
                selu(&tr, 1.673_263_2, 1.050_701)?,
                selu(&tr_c, 1.673_263_2, 1.050_701)?,
            ),
        ] {
            assert_eq!(a.dims(), b.dims());
            assert_close(
                &a.flatten_all()?.to_vec1::<f32>()?,
                &b.flatten_all()?.to_vec1::<f32>()?,
                1e-6,
                "2D transposed",
            );
        }

        // 3D permuted + narrow (non-zero start_offset)
        let base3d = Tensor::from_vec(data.clone(), &[4, 5, 6], &dev)?;
        let perm = base3d.permute((2, 0, 1))?.narrow(1, 1, 2)?;
        let perm_c = perm.contiguous()?;
        for (a, b) in [
            (hard_sigmoid(&perm)?, hard_sigmoid(&perm_c)?),
            (leaky_relu(&perm, 0.1)?, leaky_relu(&perm_c, 0.1)?),
            (mish(&perm)?, mish(&perm_c)?),
            (
                selu(&perm, 1.673_263_2, 1.050_701)?,
                selu(&perm_c, 1.673_263_2, 1.050_701)?,
            ),
        ] {
            assert_close(
                &a.flatten_all()?.to_vec1::<f32>()?,
                &b.flatten_all()?.to_vec1::<f32>()?,
                1e-6,
                "3D permuted",
            );
        }

        // 0D scalar
        let s = Tensor::from_vec(vec![-1.5f32], &[], &dev)?;
        let _ = to_vec0_round(&hard_sigmoid(&s)?, 4)?;
        assert_eq!(leaky_relu(&s, 0.2)?.dims(), &[] as &[usize]);
        assert_eq!(mish(&s)?.dims(), &[] as &[usize]);
        assert_eq!(selu(&s, 1.673_263_2, 1.050_701)?.dims(), &[] as &[usize]);
        Ok(())
    }

    #[test]
    fn test_activations_backward_grad() -> Result<()> {
        let dev = candle::Device::Cpu;
        let vals = vec![-5.0f32, -1.5, -0.5, 0.5, 1.5, 5.0];
        let n_vals = vals.len();

        // Finite-difference check for hard_sigmoid, leaky_relu, mish, selu
        let eps = 1e-3f32;
        let x_base = Tensor::from_vec(vals.clone(), &[n_vals], &dev)?;

        let check_bwd = |name: &str, f: &dyn Fn(&Tensor) -> Result<Tensor>| -> Result<()> {
            let var = candle::Var::from_tensor(&x_base)?;
            let y = f(var.as_tensor())?;
            let grads = y.backward()?;
            let g = grads.get(var.as_tensor()).unwrap().to_vec1::<f32>()?;
            for (i, &v) in vals.iter().enumerate() {
                if name == "hard_sigmoid" && ((v - (-3.0)).abs() < 1e-3 || (v - 3.0).abs() < 1e-3) {
                    continue;
                }
                let xp = Tensor::from_vec(vec![v + eps], &[1], &dev)?;
                let xm = Tensor::from_vec(vec![v - eps], &[1], &dev)?;
                let num =
                    (f(&xp)?.to_vec1::<f32>()?[0] - f(&xm)?.to_vec1::<f32>()?[0]) / (2.0 * eps);
                assert!(
                    (g[i] - num).abs() < 5e-3,
                    "{name} bwd mismatch at {i} (x={v}): got {}, num {num}",
                    g[i]
                );
            }
            Ok(())
        };

        check_bwd("hard_sigmoid", &hard_sigmoid)?;
        check_bwd("leaky_relu", &|t| leaky_relu(t, 0.2))?;
        check_bwd("mish", &mish)?;
        check_bwd("selu", &|t| selu(t, 1.673_263_2, 1.050_701))?;

        // Verify selu backward also works on f16, bf16, f64
        for dt in [DType::F16, DType::BF16, DType::F64] {
            let v = candle::Var::from_tensor(&x_base.to_dtype(dt)?)?;
            let y = selu(v.as_tensor(), 1.673_263_2, 1.050_701)?;
            let grads = y.backward()?;
            let g = grads.get(v.as_tensor()).unwrap();
            assert_eq!(g.dims(), &[n_vals]);
            assert_eq!(g.dtype(), dt);
        }
        Ok(())
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn test_activations_cross_isa_equivalence() {
        let f = activation_simd::x86_features();
        let n = 137usize; // non-multiple of 16 and 8
        let src_f32: Vec<f32> = (0..n).map(|i| ((i as f32) - 68.0) * 0.35).collect();
        let kinds = [
            ("hard_sigmoid", activation_simd::ActivationKind::HardSigmoid),
            (
                "leaky_relu",
                activation_simd::ActivationKind::LeakyRelu(0.2),
            ),
            ("mish", activation_simd::ActivationKind::Mish),
            (
                "selu",
                activation_simd::ActivationKind::Selu {
                    alpha: 1.673_263_2,
                    gamma: 1.050_701,
                },
            ),
        ];
        for &(name, kind) in &kinds {
            let mut ref_out = vec![0.0f32; n];
            for i in 0..n {
                ref_out[i] = activation_simd::eval_f32_scalar(src_f32[i], kind);
            }
            if f.avx512f && f.avx512bw && f.avx512vl {
                let mut out512 = vec![0.0f32; n];
                unsafe {
                    activation_simd::chunk_f32_avx512(
                        src_f32.as_ptr(),
                        out512.as_mut_ptr(),
                        0,
                        n,
                        kind,
                    );
                }
                for i in 0..n {
                    assert!(
                        (out512[i] - ref_out[i]).abs() <= 2e-6,
                        "{name} avx512 mismatch at {i} (x={}): avx512={} ref={}",
                        src_f32[i],
                        out512[i],
                        ref_out[i]
                    );
                }
            }
            if f.avx2 && f.fma {
                let mut out2 = vec![0.0f32; n];
                unsafe {
                    activation_simd::chunk_f32_avx2(
                        src_f32.as_ptr(),
                        out2.as_mut_ptr(),
                        0,
                        n,
                        kind,
                    );
                }
                for i in 0..n {
                    assert!(
                        (out2[i] - ref_out[i]).abs() <= 2e-6,
                        "{name} avx2 mismatch at {i} (x={}): avx2={} ref={}",
                        src_f32[i],
                        out2[i],
                        ref_out[i]
                    );
                }
            }
            // Test f16 and bf16 cross-ISA equivalence including NaN/Inf/negative values
            if f.avx512f && f.avx512bw && f.avx512vl && f.f16c && f.avx2 && f.fma {
                let mut src_bf16: Vec<half::bf16> =
                    src_f32.iter().map(|&v| half::bf16::from_f32(v)).collect();
                src_bf16[0] = half::bf16::NAN;
                src_bf16[1] = half::bf16::INFINITY;
                src_bf16[2] = half::bf16::NEG_INFINITY;
                let mut out512 = vec![half::bf16::ZERO; n];
                let mut out2 = vec![half::bf16::ZERO; n];
                unsafe {
                    activation_simd::chunk_half_avx512(
                        src_bf16.as_ptr(),
                        out512.as_mut_ptr(),
                        0,
                        n,
                        kind,
                    );
                    activation_simd::chunk_half_avx2(
                        src_bf16.as_ptr(),
                        out2.as_mut_ptr(),
                        0,
                        n,
                        kind,
                    );
                }
                for i in 0..n {
                    let a = out512[i].to_bits();
                    let b = out2[i].to_bits();
                    if out512[i].is_nan() {
                        assert!(out2[i].is_nan(), "{name} bf16 nan mismatch at {i}");
                    } else {
                        assert_eq!(
                            a, b,
                            "{name} bf16 avx512 vs avx2 bit mismatch at {i} (src={}): {a:#x} ({}) vs {b:#x} ({})",
                            src_bf16[i], out512[i], out2[i]
                        );
                    }
                }
            }
        }
    }
}
