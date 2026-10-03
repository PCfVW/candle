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
    // TODO: Should we have a specialized op for this?
    ((xs + 3.0)? / 6.0)?.clamp(0f32, 1f32)
}

pub fn mish(xs: &Tensor) -> Result<Tensor> {
    xs * (1.0 + xs.exp()?)?.log()?.tanh()
}

pub fn leaky_relu(xs: &Tensor, negative_slope: f64) -> Result<Tensor> {
    let zeros = xs.zeros_like()?;
    xs.maximum(&zeros)? + xs.minimum(&zeros)? * negative_slope
}

pub fn selu(xs: &Tensor, alpha: f32, gamma: f32) -> Result<Tensor> {
    let is_pos = xs.gt(0f32)?;
    let alpha_t = Tensor::full(alpha, xs.dims(), xs.device())?;
    let neg = xs.exp()?.mul(&alpha_t)?.sub(&alpha_t)?;
    let selu = is_pos.where_cond(xs, &neg)?;
    let gamma_t = Tensor::full(gamma, xs.dims(), xs.device())?;
    selu.broadcast_mul(&gamma_t)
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

    fn bwd(&self, _arg: &Tensor, res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
        Ok(Some(Self::bwd_impl(res, grad_res)?))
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
    xs.apply_op1(SoftmaxLastDim)
}

/// The layer-norm input gradient as one fused launch; see `LayerNorm::bwd`.
///
/// Arguments are `(x, gamma, dy)`, all contiguous and of the same float dtype;
/// the output is `dx` with `x`'s shape. Mirrors ATen's
/// `layer_norm_grad_input_kernel`; the mean and rstd are recomputed in-kernel
/// because candle's single-output forward cannot save them.
struct LayerNormBwdDx {
    eps: f32,
}

/// The scalar reference implementation, shared by the CPU path and the tests.
fn layernorm_bwd_dx_rows<T: candle::WithDType>(
    x: &[T],
    alpha: &[T],
    dy: &[T],
    n_cols: usize,
    eps: f32,
) -> Vec<T> {
    let mut dst = vec![T::from_f64(0.0); x.len()];
    let n = n_cols as f64;
    for (row, chunk) in x.chunks(n_cols).enumerate() {
        let base = row * n_cols;
        let mut sum = 0f64;
        let mut sum_sq = 0f64;
        for value in chunk {
            let v = value.to_f64();
            sum += v;
            sum_sq += v * v;
        }
        let mean = sum / n;
        let var = sum_sq / n - mean * mean;
        let inv_std = 1.0 / (var + f64::from(eps)).sqrt();
        let mut s1 = 0f64;
        let mut s2 = 0f64;
        for col in 0..n_cols {
            let a = alpha[col].to_f64();
            let g = dy[base + col].to_f64() * a;
            let xhat = (x[base + col].to_f64() - mean) * inv_std;
            s1 += g;
            s2 += g * xhat;
        }
        let (k1, k2) = (s1 / n, s2 / n);
        for col in 0..n_cols {
            let a = alpha[col].to_f64();
            let g = dy[base + col].to_f64() * a;
            let xhat = (x[base + col].to_f64() - mean) * inv_std;
            dst[base + col] = T::from_f64((g - k1 - xhat * k2) * inv_std);
        }
    }
    dst
}

impl candle::CustomOp3 for LayerNormBwdDx {
    fn name(&self) -> &'static str {
        "layer-norm-bwd-dx"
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
        fn contiguous<'a, T>(storage: &'a [T], layout: &Layout) -> Result<&'a [T]> {
            match layout.contiguous_offsets() {
                None => candle::bail!("layer-norm-bwd-dx expects contiguous inputs"),
                Some((o1, o2)) => Ok(&storage[o1..o2]),
            }
        }
        let n_cols = l1.shape().dims().last().copied().unwrap_or(1);
        match (s1, s2, s3) {
            (CpuStorage::F32(x), CpuStorage::F32(alpha), CpuStorage::F32(dy)) => {
                let dst = layernorm_bwd_dx_rows(
                    contiguous(x, l1)?,
                    contiguous(alpha, l2)?,
                    contiguous(dy, l3)?,
                    n_cols,
                    self.eps,
                );
                Ok((CpuStorage::F32(dst), l1.shape().clone()))
            }
            (CpuStorage::F64(x), CpuStorage::F64(alpha), CpuStorage::F64(dy)) => {
                let dst = layernorm_bwd_dx_rows(
                    contiguous(x, l1)?,
                    contiguous(alpha, l2)?,
                    contiguous(dy, l3)?,
                    n_cols,
                    self.eps,
                );
                Ok((CpuStorage::F64(dst), l1.shape().clone()))
            }
            _ => candle::bail!("layer-norm-bwd-dx expects f32 or f64 inputs of one dtype"),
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
                x: &CudaSlice<T>,
                x_layout: &Layout,
                alpha: &CudaSlice<T>,
                alpha_layout: &Layout,
                dy: &CudaSlice<T>,
                dy_layout: &Layout,
                dev: &CudaDevice,
            ) -> Result<CudaSlice<T>> {
                let x = match x_layout.contiguous_offsets() {
                    None => candle::bail!("input has to be contiguous"),
                    Some((o1, o2)) => x.slice(o1..o2),
                };
                let alpha = match alpha_layout.contiguous_offsets() {
                    None => candle::bail!("alpha has to be contiguous"),
                    Some((o1, o2)) => alpha.slice(o1..o2),
                };
                let dy = match dy_layout.contiguous_offsets() {
                    None => candle::bail!("dy has to be contiguous"),
                    Some((o1, o2)) => dy.slice(o1..o2),
                };
                let el = x_layout.shape().elem_count();
                let dims = x_layout.shape().dims();
                let dim_m1 = dims[dims.len() - 1];
                let (n_rows, n_cols) = (el / dim_m1, dim_m1);

                let block_size = if n_cols < 1024 { 32 } else { 1024 };
                let cfg = LaunchConfig {
                    grid_dim: (n_rows as u32, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                };
                let func =
                    dev.get_or_load_func(&kernel_name::<T>("layernorm_bwd_dx"), &kernels::REDUCE)?;
                // SAFETY: Set later by running the kernel.
                let dst = unsafe { dev.alloc::<T>(el)? };
                let mut builder = func.builder();
                builder.arg(&x);
                builder.arg(&alpha);
                builder.arg(&dy);
                builder.arg(&dst);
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
}

/// The softmax input gradient as one fused launch; see `SoftmaxLastDim::bwd_impl`.
///
/// Arguments are `(y, dy)` with `y` the SAVED forward output; the output is
/// `dx = y * (dy - sum(dy * y))`, PyTorch's `_softmax_backward_data`.
struct SoftmaxBwdDx;

/// The scalar reference implementation, shared by the CPU path and the tests.
fn softmax_bwd_dx_rows<T: candle::WithDType>(y: &[T], dy: &[T], n_cols: usize) -> Vec<T> {
    let mut dst = vec![T::from_f64(0.0); y.len()];
    for row in 0..y.len() / n_cols {
        let base = row * n_cols;
        let mut acc = 0f64;
        for col in 0..n_cols {
            acc += y[base + col].to_f64() * dy[base + col].to_f64();
        }
        for col in 0..n_cols {
            let yi = y[base + col].to_f64();
            let di = dy[base + col].to_f64();
            dst[base + col] = T::from_f64(yi * (di - acc));
        }
    }
    dst
}

impl candle::CustomOp2 for SoftmaxBwdDx {
    fn name(&self) -> &'static str {
        "softmax-bwd-dx"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        fn contiguous<'a, T>(storage: &'a [T], layout: &Layout) -> Result<&'a [T]> {
            match layout.contiguous_offsets() {
                None => candle::bail!("softmax-bwd-dx expects contiguous inputs"),
                Some((o1, o2)) => Ok(&storage[o1..o2]),
            }
        }
        let n_cols = l1.shape().dims().last().copied().unwrap_or(1);
        match (s1, s2) {
            (CpuStorage::F32(y), CpuStorage::F32(dy)) => {
                let dst = softmax_bwd_dx_rows(contiguous(y, l1)?, contiguous(dy, l2)?, n_cols);
                Ok((CpuStorage::F32(dst), l1.shape().clone()))
            }
            (CpuStorage::F64(y), CpuStorage::F64(dy)) => {
                let dst = softmax_bwd_dx_rows(contiguous(y, l1)?, contiguous(dy, l2)?, n_cols);
                Ok((CpuStorage::F64(dst), l1.shape().clone()))
            }
            _ => candle::bail!("softmax-bwd-dx expects f32 or f64 inputs of one dtype"),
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

        struct S;
        impl Map2 for S {
            fn f<T: DeviceRepr + WithDType>(
                &self,
                y: &CudaSlice<T>,
                y_layout: &Layout,
                dy: &CudaSlice<T>,
                dy_layout: &Layout,
                dev: &CudaDevice,
            ) -> Result<CudaSlice<T>> {
                let y = match y_layout.contiguous_offsets() {
                    None => candle::bail!("input has to be contiguous"),
                    Some((o1, o2)) => y.slice(o1..o2),
                };
                let dy = match dy_layout.contiguous_offsets() {
                    None => candle::bail!("dy has to be contiguous"),
                    Some((o1, o2)) => dy.slice(o1..o2),
                };
                let el = y_layout.shape().elem_count();
                let dims = y_layout.shape().dims();
                let dim_m1 = dims[dims.len() - 1];
                let (n_rows, n_cols) = (el / dim_m1, dim_m1);

                let block_size = if n_cols < 1024 { 32 } else { 1024 };
                let cfg = LaunchConfig {
                    grid_dim: (n_rows as u32, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                };
                let func =
                    dev.get_or_load_func(&kernel_name::<T>("softmax_bwd_dx"), &kernels::REDUCE)?;
                // SAFETY: Set later by running the kernel.
                let dst = unsafe { dev.alloc::<T>(el)? };
                let mut builder = func.builder();
                builder.arg(&y);
                builder.arg(&dy);
                builder.arg(&dst);
                candle::builder_arg!(builder, n_cols as i32, block_size as i32);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(dst)
            }
        }

        use candle::backend::BackendStorage;
        let dev = s1.device();
        let slice = S.map(&s1.slice, l1, &s2.slice, l2, dev)?;
        let dst = candle::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, l1.shape().clone()))
    }
}

impl SoftmaxLastDim {
    /// The softmax jacobian-vector product, `dx = y * (dy - sum_h(dy * y))` — the formula of
    /// PyTorch's `_softmax_backward_data` reference decomposition. Only the saved output `y` is
    /// needed; nothing is recomputed. Half-precision inputs run the two reductions in `f32`,
    /// mirroring the composed path.
    fn bwd_impl(res: &Tensor, grad_res: &Tensor) -> Result<Tensor> {
        let x_dtype = res.dtype();
        let internal = match x_dtype {
            candle::DType::F16 | candle::DType::BF16 => candle::DType::F32,
            d => d,
        };
        let y = res.to_dtype(internal)?.contiguous()?;
        let dy = grad_res.to_dtype(internal)?.contiguous()?;
        y.apply_op2_no_bwd(&dy, &SoftmaxBwdDx)?.to_dtype(x_dtype)
    }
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

/// The fused layer norm.
///
/// On cuda with f32 tensors the forward also writes each row's mean and rstd, and keeps them
/// here for the backward. candle hands `bwd` the very op instance that ran the forward
/// (`apply_op3` wraps it in the `Arc` the graph holds), so the statistics reach the backward
/// without a second output; ATen's `native_layer_norm` returns them as extra outputs instead.
#[derive(Debug)]
struct LayerNorm {
    eps: f32,
    /// `(mean, rstd)`, f32 `[rows]`, set by the cuda f32 forward; `None` elsewhere.
    stats: std::sync::Mutex<Option<(Tensor, Tensor)>>,
}

/// The layer-norm input gradient from the row statistics the forward SAVED, as ATen's
/// `layer_norm_grad_input_kernel_vectorized` consumes them. Arguments `(x, gamma, dy)`, f32,
/// contiguous; cuda only (the statistics are only saved there). Bit-identical to
/// `LayerNormBwdDx`, which recomputes the same statistics with the same reduction.
// EXPLICIT: read by the cuda forward only; without the feature the op is never built.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct LayerNormBwdDxStats {
    mean: Tensor,
    rstd: Tensor,
}

/// The layer-norm parameter gradients `[dgamma; dbeta]` (`[2, hidden]`) in ONE launch, from the
/// saved row statistics: a port of ATen's `GammaBetaBackwardCUDAKernelTemplate`. Arguments
/// `(x, dy)`, f32, contiguous; cuda only.
// EXPLICIT: read by the cuda forward only; without the feature the op is never built.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct LayerNormBwdGammaBeta {
    mean: Tensor,
    rstd: Tensor,
}

/// The contiguous f32 view of a cuda operand; `what` names the op in the error.
#[cfg(feature = "cuda")]
fn contiguous_f32<'a>(
    s: &'a candle::CudaStorage,
    l: &Layout,
    what: &str,
) -> Result<candle::cuda_backend::cudarc::driver::CudaView<'a, f32>> {
    match l.contiguous_offsets() {
        None => candle::bail!("{what} expects contiguous inputs"),
        Some((o1, o2)) => Ok(s.as_cuda_slice::<f32>()?.slice(o1..o2)),
    }
}

/// The device slice behind a saved f32 statistics tensor.
#[cfg(feature = "cuda")]
fn saved_stat_slice(t: &Tensor) -> Result<candle::cuda_backend::cudarc::driver::CudaSlice<f32>> {
    let (storage, layout) = t.storage_and_layout();
    match &*storage {
        candle::Storage::Cuda(c) => {
            if layout.start_offset() != 0 || !layout.is_contiguous() {
                candle::bail!("layer-norm: saved statistics must be a fresh contiguous buffer")
            }
            Ok(c.as_cuda_slice::<f32>()?.clone())
        }
        _ => candle::bail!("layer-norm: saved statistics are not on cuda"),
    }
}

impl candle::CustomOp3 for LayerNormBwdDxStats {
    fn name(&self) -> &'static str {
        "layer-norm-bwd-dx-stats"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle::bail!("layer-norm-bwd-dx-stats runs on cuda only (statistics are saved there)")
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
        use candle::backend::BackendStorage;
        use candle::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle::cuda_backend::{kernels, WrapErr};

        let what = "layer-norm-bwd-dx-stats";
        let x = contiguous_f32(s1, l1, what)?;
        let alpha = contiguous_f32(s2, l2, what)?;
        let dy = contiguous_f32(s3, l3, what)?;
        let (mean, rstd) = (saved_stat_slice(&self.mean)?, saved_stat_slice(&self.rstd)?);
        let el = l1.shape().elem_count();
        let n_cols = l1.dims()[l1.shape().rank() - 1];
        let n_rows = el / n_cols;
        // The block size rule of `LayerNormBwdDx` (and of the forward): same reduction order.
        let block_size = if n_cols < 1024 { 32 } else { 1024 };
        let cfg = LaunchConfig {
            grid_dim: (n_rows as u32, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: 0,
        };
        let dev = s1.device();
        let func = dev.get_or_load_func("layernorm_bwd_dx_stats_f32", &kernels::REDUCE)?;
        // SAFETY: every element is written by the kernel (one block per row, all columns).
        let dst = unsafe { dev.alloc::<f32>(el)? };
        let mut builder = func.builder();
        builder.arg(&x);
        builder.arg(&alpha);
        builder.arg(&dy);
        builder.arg(&mean);
        builder.arg(&rstd);
        builder.arg(&dst);
        candle::builder_arg!(builder, n_cols as i32, block_size as i32);
        // SAFETY: ffi; reads x, alpha, dy (el / n_cols / el floats) and n_rows statistics.
        unsafe { builder.launch(cfg) }.w()?;
        Ok((
            candle::CudaStorage::wrap_cuda_slice(dst, dev.clone()),
            l1.shape().clone(),
        ))
    }
}

impl candle::CustomOp2 for LayerNormBwdGammaBeta {
    fn name(&self) -> &'static str {
        "layer-norm-bwd-gamma-beta"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle::bail!("layer-norm-bwd-gamma-beta runs on cuda only (statistics are saved there)")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::backend::BackendStorage;
        use candle::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle::cuda_backend::{kernels, WrapErr};

        let what = "layer-norm-bwd-gamma-beta";
        let (x, dy) = (contiguous_f32(s1, l1, what)?, contiguous_f32(s2, l2, what)?);
        let (mean, rstd) = (saved_stat_slice(&self.mean)?, saved_stat_slice(&self.rstd)?);
        let el = l1.shape().elem_count();
        let n_cols = l1.dims()[l1.shape().rank() - 1];
        let n_rows = el / n_cols;
        // ATen's launch for 256 <= rows < 64K: block (32, 32), grid ceil(cols / 32) -- times
        // `splits` slices of the rows (ATen's large-M variant), so a wide card has blocks to run:
        // one per 1024 rows, at most 32. A function of the row count only, never of the card, so
        // every card adds in the same order; 1 is the single-pass kernel.
        let splits = (n_rows / 1024).clamp(1, 32);
        let cfg = LaunchConfig {
            grid_dim: (n_cols.div_ceil(32) as u32, splits as u32, 1),
            block_dim: (32, 32, 1),
            shared_mem_bytes: 0,
        };
        let dev = s1.device();
        let func = dev.get_or_load_func("layernorm_bwd_gamma_beta_f32", &kernels::REDUCE)?;
        // SAFETY: every element is written: each split's dgamma and dbeta by its column warps.
        let part = unsafe { dev.alloc::<f32>(splits * 2 * n_cols)? };
        let mut builder = func.builder();
        builder.arg(&dy);
        builder.arg(&x);
        builder.arg(&mean);
        builder.arg(&rstd);
        builder.arg(&part);
        candle::builder_arg!(builder, n_rows as i32, n_cols as i32);
        // SAFETY: ffi; reads dy and x (el floats each) and n_rows statistics.
        unsafe { builder.launch(cfg) }.w()?;
        let dst = if splits == 1 {
            part
        } else {
            let func =
                dev.get_or_load_func("layernorm_bwd_gamma_beta_sum_f32", &kernels::REDUCE)?;
            let n = 2 * n_cols;
            // SAFETY: one thread per element writes it.
            let dst = unsafe { dev.alloc::<f32>(n)? };
            let mut builder = func.builder();
            builder.arg(&part);
            builder.arg(&dst);
            candle::builder_arg!(builder, splits as i32, n as i32);
            let cfg = LaunchConfig {
                grid_dim: (n.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: ffi; reads splits x n partials, writes n.
            unsafe { builder.launch(cfg) }.w()?;
            dst
        };
        Ok((
            candle::CudaStorage::wrap_cuda_slice(dst, dev.clone()),
            Shape::from((2, n_cols)),
        ))
    }
}

impl candle::CustomOp3 for LayerNorm {
    fn name(&self) -> &'static str {
        "layer-norm"
    }

    /// The layer-norm backward, following PyTorch's `native_layer_norm_backward` reference
    /// decomposition: with `g = dy * gamma` and row statistics over the hidden axis,
    /// `dx = rstd/N * (N*g - sum_h(g) - x_hat * sum_h(g * x_hat))`,
    /// `dgamma = sum_outer(dy * x_hat)`, `dbeta = sum_outer(dy)`.
    ///
    /// ATen's CUDA kernels consume the mean and rstd SAVED by the forward; a `CustomOp` has a
    /// single output, so they are recomputed here from `arg1` (five extra kernels of the ~11
    /// total). Making the forward save them needs a multi-output native op — the next rung,
    /// not this change. Half-precision inputs compute in `f32` end to end, mirroring both the
    /// fused forward kernel and the composed path.
    fn bwd(
        &self,
        arg1: &Tensor,
        arg2: &Tensor,
        _arg3: &Tensor,
        _res: &Tensor,
        grad_res: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
        // The forward saved its row statistics (cuda, f32): ATen's backward, two launches.
        let saved = self
            .stats
            .lock()
            .map_err(|_| candle::Error::Msg("layer-norm: statistics lock poisoned".into()))?
            .clone();
        if let Some((mean, rstd)) = saved {
            if [arg1.dtype(), arg2.dtype(), grad_res.dtype()] == [DType::F32; 3] {
                let x = arg1.contiguous()?;
                let gamma = arg2.contiguous()?;
                let dy = grad_res.contiguous()?;
                let dx = x.apply_op3_no_bwd(
                    &gamma,
                    &dy,
                    &LayerNormBwdDxStats {
                        mean: mean.clone(),
                        rstd: rstd.clone(),
                    },
                )?;
                let gb = x.apply_op2_no_bwd(&dy, &LayerNormBwdGammaBeta { mean, rstd })?;
                return Ok((Some(dx), Some(gb.get(0)?), Some(gb.get(1)?)));
            }
        }

        let x_dtype = arg1.dtype();
        let internal = match x_dtype {
            candle::DType::F16 | candle::DType::BF16 => candle::DType::F32,
            d => d,
        };
        let hidden = arg1.dim(D::Minus1)?;
        let n = hidden as f64;
        let x = arg1.to_dtype(internal)?;
        let dy = grad_res.to_dtype(internal)?;
        let gamma = arg2.to_dtype(internal)?;

        let x = x.contiguous()?;
        let dy = dy.contiguous()?;
        let dx = x
            .apply_op3_no_bwd(&gamma, &dy, &LayerNormBwdDx { eps: self.eps })?
            .to_dtype(x_dtype)?;

        // dgamma/dbeta reduce over ROWS -- a different memory pattern (ATen ships
        // a separate GammaBetaBackwardCUDAKernel); two column reductions over
        // (M, H) are cheap and stay composed. x_hat is recomputed for dgamma
        // once, not thirteen times.
        let mu = (x.sum_keepdim(D::Minus1)? / n)?;
        let xc = x.broadcast_sub(&mu)?;
        let var = (xc.sqr()?.sum_keepdim(D::Minus1)? / n)?;
        let rstd = (var + self.eps as f64)?.sqrt()?.recip()?;
        let x_hat = xc.broadcast_mul(&rstd)?;

        // A column reduction IS a matvec: ones(1, M) @ X runs through cuBLAS at
        // memory bandwidth, where the generic strided reduce kernel measured ~8x
        // slower on (rows, hidden) at these sizes. Same arithmetic, same result.
        let rows = dy.elem_count() / hidden;
        let ones = Tensor::ones((1, rows), dy.dtype(), dy.device())?;
        let d_gamma = ones
            .matmul(&(&dy * &x_hat)?.reshape((rows, hidden))?)?
            .reshape(hidden)?
            .to_dtype(arg2.dtype())?;
        let d_beta = ones
            .matmul(&dy.reshape((rows, hidden))?)?
            .reshape(hidden)?
            .to_dtype(arg2.dtype())?;
        Ok((Some(dx), Some(d_gamma), Some(d_beta)))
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
        if [s1.dtype(), s2.dtype(), s3.dtype()] == [DType::F32; 3] {
            return self.cuda_fwd_f32_saving_stats(s1, l1, s2, l2, s3, l3);
        }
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

impl LayerNorm {
    /// The cuda f32 forward: the same kernel body as `layernorm_f32`, entered through
    /// `layernorm_stats_f32` so lane 0 of each row also writes its mean and rstd, kept in
    /// `self.stats` for `bwd`.
    #[cfg(feature = "cuda")]
    fn cuda_fwd_f32_saving_stats(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
        s3: &candle::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::backend::BackendStorage;
        use candle::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle::cuda_backend::{kernels, WrapErr};

        let what = "layer-norm";
        let src = contiguous_f32(s1, l1, what)?;
        let alpha = contiguous_f32(s2, l2, what)?;
        let beta = contiguous_f32(s3, l3, what)?;
        let el = l1.shape().elem_count();
        let n_cols = l1.dims()[l1.shape().rank() - 1];
        let n_rows = el / n_cols;
        let block_size = if n_cols < 1024 { 32 } else { 1024 };
        let cfg = LaunchConfig {
            grid_dim: (n_rows as u32, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: 0,
        };
        let dev = s1.device();
        let func = dev.get_or_load_func("layernorm_stats_f32", &kernels::REDUCE)?;
        // SAFETY: every element is written by the kernel (one block per row: all columns of
        // dst, and that row's mean and rstd).
        let (dst, mean, rstd) = unsafe {
            (
                dev.alloc::<f32>(el)?,
                dev.alloc::<f32>(n_rows)?,
                dev.alloc::<f32>(n_rows)?,
            )
        };
        let mut builder = func.builder();
        builder.arg(&src);
        builder.arg(&dst);
        builder.arg(&alpha);
        builder.arg(&beta);
        builder.arg(&mean);
        builder.arg(&rstd);
        candle::builder_arg!(builder, n_cols as i32, block_size as i32, self.eps);
        // SAFETY: ffi.
        unsafe { builder.launch(cfg) }.w()?;

        let stat = |slice| {
            Tensor::from_storage(
                candle::Storage::Cuda(candle::CudaStorage::wrap_cuda_slice(slice, dev.clone())),
                n_rows,
                candle::op::BackpropOp::none(),
                false,
            )
        };
        *self
            .stats
            .lock()
            .map_err(|_| candle::Error::Msg("layer-norm: statistics lock poisoned".into()))? =
            Some((stat(mean), stat(rstd)));
        Ok((
            candle::CudaStorage::wrap_cuda_slice(dst, dev.clone()),
            l1.shape().clone(),
        ))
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
    xs.apply_op3(
        alpha,
        beta,
        LayerNorm {
            eps,
            stats: std::sync::Mutex::default(),
        },
    )
}

/// The linear layer with its bias fused into the matmul, `y = x @ w^T + b`.
///
/// On cuda with f32 tensors the forward is a single `cublasLtMatmul` carrying the bias in a
/// `CUBLASLT_EPILOGUE_BIAS` epilogue, the same fusion ATen's `addmm` uses for `nn.Linear`
/// (`useLtInterface` in `Blas.cpp`). Everywhere else a scalar reference implementation runs, so
/// the op stays testable on cpu; performance-sensitive cpu callers should keep the composed
/// `matmul` + `broadcast_add` form.
struct LinearB;

/// The scalar reference implementation, shared by the CPU path and the tests. `x` is `(m, k)`
/// row-major, `w` is `(n, k)` — the `(out, in)` layout `Linear` stores — and `b` has `n`
/// elements.
fn linear_b_rows<T: candle::WithDType>(
    x: &[T],
    w: &[T],
    b: &[T],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<T> {
    let mut dst = vec![T::from_f64(0.0); m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = b[col].to_f64();
            for i in 0..k {
                acc += x[row * k + i].to_f64() * w[col * k + i].to_f64();
            }
            dst[row * n + col] = T::from_f64(acc);
        }
    }
    dst
}

/// The per-stream `cublasLt` handles behind [`linear_with_bias`], created lazily. Each handle
/// owns its workspace buffer and launches on the stream it was created with, so the cache key is
/// the raw stream pointer: same device object, same handle.
#[cfg(feature = "cuda")]
mod cublaslt {
    use candle::cuda_backend::cudarc::cublaslt::{
        sys, CudaBlasLT, Matmul, MatmulShared, Workspace,
    };
    use candle::cuda_backend::cudarc::driver::CudaStream;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    /// A `CudaBlasLT` pinned to strict `CUBLAS_COMPUTE_32F`. cudarc's own `Matmul<f32>` impl
    /// picks `CUBLAS_COMPUTE_32F_FAST_TF32`, which is exactly the fp32 numerics drift PyTorch
    /// keeps behind the default-off `allow_tf32` switch (`gemm_and_bias` in ATen's
    /// `CUDABlas.cpp`), so it must not be the default here either.
    pub(super) struct BlasLtF32(CudaBlasLT);

    impl MatmulShared for BlasLtF32 {
        fn handle(&self) -> &sys::cublasLtHandle_t {
            self.0.handle()
        }

        fn workspace(&self) -> &Workspace {
            self.0.workspace()
        }

        fn stream(&self) -> &Arc<CudaStream> {
            self.0.stream()
        }
    }

    impl Matmul<f32> for BlasLtF32 {
        fn matrix_type() -> sys::cudaDataType {
            sys::cudaDataType_t::CUDA_R_32F
        }

        fn compute_type() -> sys::cublasComputeType_t {
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F
        }
    }

    pub(super) fn handle(dev: &candle::CudaDevice) -> candle::Result<Arc<BlasLtF32>> {
        static HANDLES: OnceLock<Mutex<HashMap<usize, Arc<BlasLtF32>>>> = OnceLock::new();
        let stream = dev.cuda_stream();
        let key = stream.cu_stream() as usize;
        let mut handles = HANDLES
            .get_or_init(Mutex::default)
            .lock()
            .expect("cublaslt handle cache poisoned");
        if let Some(handle) = handles.get(&key) {
            return Ok(handle.clone());
        }
        let handle = CudaBlasLT::new(stream)
            .map_err(|err| candle::Error::Msg(format!("cublaslt handle creation: {err:?}")))?;
        let handle = Arc::new(BlasLtF32(handle));
        handles.insert(key, handle.clone());
        Ok(handle)
    }
}

impl candle::CustomOp3 for LinearB {
    fn name(&self) -> &'static str {
        "linear-b"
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
        fn contiguous<'a, T>(storage: &'a [T], layout: &Layout) -> Result<&'a [T]> {
            match layout.contiguous_offsets() {
                None => candle::bail!("linear-b expects contiguous inputs"),
                Some((o1, o2)) => Ok(&storage[o1..o2]),
            }
        }
        let (m, k) = l1.shape().dims2()?;
        let (n, k_w) = l2.shape().dims2()?;
        if k_w != k || l3.shape().dims1()? != n {
            candle::bail!(
                "shape mismatch in linear-b x: {:?} w: {:?} b: {:?}",
                l1.shape(),
                l2.shape(),
                l3.shape()
            )
        }
        match (s1, s2, s3) {
            (CpuStorage::F32(x), CpuStorage::F32(w), CpuStorage::F32(b)) => {
                let dst = linear_b_rows(
                    contiguous(x, l1)?,
                    contiguous(w, l2)?,
                    contiguous(b, l3)?,
                    m,
                    n,
                    k,
                );
                Ok((CpuStorage::F32(dst), (m, n).into()))
            }
            (CpuStorage::F64(x), CpuStorage::F64(w), CpuStorage::F64(b)) => {
                let dst = linear_b_rows(
                    contiguous(x, l1)?,
                    contiguous(w, l2)?,
                    contiguous(b, l3)?,
                    m,
                    n,
                    k,
                );
                Ok((CpuStorage::F64(dst), (m, n).into()))
            }
            _ => candle::bail!("linear-b expects f32 or f64 inputs of one dtype"),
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
        use candle::backend::BackendStorage;
        use candle::cuda_backend::cudarc::cublaslt::{Matmul, MatmulConfig};

        let (m, k) = l1.shape().dims2()?;
        let (n, k_w) = l2.shape().dims2()?;
        if k_w != k || l3.shape().dims1()? != n {
            candle::bail!(
                "shape mismatch in linear-b x: {:?} w: {:?} b: {:?}",
                l1.shape(),
                l2.shape(),
                l3.shape()
            )
        }
        fn view<'a>(
            slice: &'a candle::cuda_backend::cudarc::driver::CudaSlice<f32>,
            layout: &Layout,
        ) -> Result<candle::cuda_backend::cudarc::driver::CudaView<'a, f32>> {
            match layout.contiguous_offsets() {
                None => candle::bail!("linear-b expects contiguous inputs"),
                Some((o1, o2)) => Ok(slice.slice(o1..o2)),
            }
        }
        let x = view(s1.as_cuda_slice::<f32>()?, l1)?;
        let w = view(s2.as_cuda_slice::<f32>()?, l2)?;
        let b = view(s3.as_cuda_slice::<f32>()?, l3)?;

        let dev = s1.device();
        let blaslt = cublaslt::handle(dev)?;
        // SAFETY: fully written by the matmul below.
        let mut y = unsafe { dev.alloc::<f32>(m * n)? };
        // cublasLt is column-major: the row-major `y = x @ w^T` is the column-major
        // `y^T = w @ x^T`, with `w`'s row-major `(n, k)` buffer read as the `(k, n)` matrix it
        // transposes and `x`'s as `x^T` directly. The bias vector spans the `m_lt = n` rows of
        // the column-major output, one entry per output feature.
        let cfg = MatmulConfig {
            transa: true,
            transb: false,
            transc: false,
            m: n as u64,
            n: m as u64,
            k: k as u64,
            alpha: 1.0,
            lda: k as i64,
            ldb: k as i64,
            beta: 0.0,
            ldc: n as i64,
            stride_a: None,
            stride_b: None,
            stride_c: None,
            stride_bias: None,
            batch_size: None,
        };
        // SAFETY: ffi; pointers and leading dimensions all derive from the shapes checked above.
        unsafe { blaslt.matmul(cfg, &w, &x, &mut y, Some(&b), None) }
            .map_err(|err| candle::Error::Msg(format!("linear-b cublaslt matmul: {err:?}")))?;
        let dst = candle::CudaStorage::wrap_cuda_slice(y, dev.clone());
        Ok((dst, (m, n).into()))
    }

    fn bwd(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        _res: &Tensor,
        grad_res: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
        // The textbook decomposition: dx = dy @ w, dw = dy^T @ x, db = colsum(dy). The column
        // sum runs as a `(1, m) @ dy` matvec so it stays a single gemm launch on cuda.
        let dy = grad_res.contiguous()?;
        let (m, _n) = dy.dims2()?;
        let dx = dy.matmul(w)?;
        let dw = dy.t()?.matmul(x)?;
        let ones = Tensor::ones((1, m), dy.dtype(), dy.device())?;
        let db = ones.matmul(&dy)?.reshape(b.shape())?;
        Ok((Some(dx), Some(dw), Some(db)))
    }
}

/// The fused linear layer with bias, `y = x @ w^T + b`, with the bias applied inside the matmul
/// kernel rather than as a separate broadcast add.
///
/// `w` is `(out, in)` and `b` is `(out,)` — the `Linear` layout. Inputs of rank above 2 are
/// flattened to `(rows, in)` and the leading dimensions restored on the output.
///
/// ```rust
/// use candle::{Tensor, Device::Cpu};
/// # fn main() -> candle::Result<()> {
/// let x = Tensor::new(&[[10f32, 100.]], &Cpu)?;
/// let w = Tensor::new(&[[1f32, 2.], [3., 4.], [5., 6.]], &Cpu)?;
/// let b = Tensor::new(&[1f32, 2., 3.], &Cpu)?;
/// let y = candle_nn::ops::linear_with_bias(&x, &w, &b)?;
/// assert_eq!(y.to_vec2::<f32>()?, &[[211.0, 432.0, 653.0]]);
/// # Ok(()) }
/// ```
pub fn linear_with_bias(xs: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (n, k) = w.dims2()?;
    let x_dims = xs.dims();
    let Some((&k_x, leading)) = x_dims.split_last() else {
        candle::bail!("linear-b expects a rank >= 1 input, got {:?}", xs.shape())
    };
    if k_x != k {
        candle::bail!(
            "shape mismatch in linear-b x: {:?} w: {:?}",
            xs.shape(),
            w.shape()
        )
    }
    let rows = leading.iter().product::<usize>();
    let y = xs.reshape((rows, k))?.apply_op3(w, b, LinearB)?;
    let mut y_dims = leading.to_vec();
    y_dims.push(n);
    y.reshape(y_dims)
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
