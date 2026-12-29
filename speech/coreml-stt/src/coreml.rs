// Copyright (c) The Vulpine authors. Licensed under MIT OR Apache-2.0 (see the
// workspace `license` field).
//
// Thin, safe wrappers over the CoreML Objective-C API via `objc2`.
//
// Written against Apple's published CoreML documentation
// (MLModel, MLModelConfiguration.computeUnits, MLMultiArray,
// MLDictionaryFeatureProvider, MLComputePlan / MLModelStructure) and the
// `objc2-core-ml` generated bindings. Every `unsafe` block below is an
// Objective-C message send; each is commented with why it is sound.

use std::cell::RefCell;
use std::ffi::c_void;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::mpsc;
use std::time::Duration;

/// Upper bound on MLMultiArray byte allocations read back into Rust memory (256 MiB).
pub const MAX_MULTIARRAY_BYTES: usize = 256 * 1024 * 1024;
/// Maximum wall time to wait for CoreML's asynchronous `MLComputePlan` completion handler.
const PLACEMENT_TIMEOUT: Duration = Duration::from_secs(60);

use anyhow::{anyhow, bail, Context, Result};
use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::AnyThread;
use objc2_core_ml::{
    MLComputePlan, MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue,
    MLModel, MLModelConfiguration, MLMultiArray, MLMultiArrayDataType, MLNeuralEngineComputeDevice,
};
use objc2_foundation::{NSArray, NSDictionary, NSError, NSInteger, NSNumber, NSString, NSURL};

/// Which processors CoreML may schedule a model on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeUnits {
    /// CPU only. The control row: no ANE, no GPU.
    CpuOnly,
    /// CPU + Apple Neural Engine. What this crate is for.
    CpuAndNeuralEngine,
    /// CPU + GPU.
    CpuAndGpu,
    /// Everything CoreML can find.
    All,
}

impl ComputeUnits {
    fn to_ml(self) -> MLComputeUnits {
        match self {
            ComputeUnits::CpuOnly => MLComputeUnits::CPUOnly,
            ComputeUnits::CpuAndNeuralEngine => MLComputeUnits::CPUAndNeuralEngine,
            ComputeUnits::CpuAndGpu => MLComputeUnits::CPUAndGPU,
            ComputeUnits::All => MLComputeUnits::All,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ComputeUnits::CpuOnly => "cpu_only",
            ComputeUnits::CpuAndNeuralEngine => "cpu_and_neural_engine",
            ComputeUnits::CpuAndGpu => "cpu_and_gpu",
            ComputeUnits::All => "all",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "cpu_only" | "cpu" => ComputeUnits::CpuOnly,
            "cpu_and_neural_engine" | "ane" => ComputeUnits::CpuAndNeuralEngine,
            "cpu_and_gpu" | "gpu" => ComputeUnits::CpuAndGpu,
            "all" => ComputeUnits::All,
            other => bail!(
                "unknown compute units {other:?} (want cpu_only | cpu_and_neural_engine | cpu_and_gpu | all)"
            ),
        })
    }
}

fn ns_url(path: &Path) -> Result<Retained<NSURL>> {
    let s = path
        .to_str()
        .ok_or_else(|| anyhow!("path {} is not valid UTF-8", path.display()))?;
    Ok(NSURL::fileURLWithPath(&NSString::from_str(s)))
}

fn err_text(e: &NSError) -> String {
    e.localizedDescription().to_string()
}

fn shape_array(shape: &[usize]) -> Result<Retained<NSArray<NSNumber>>> {
    let mut nums = Vec::with_capacity(shape.len());
    for &d in shape {
        let dim = isize::try_from(d)
            .map_err(|_out_of_range| anyhow!("shape dimension {d} exceeds isize::MAX"))?;
        nums.push(NSNumber::new_isize(dim));
    }
    Ok(NSArray::from_retained_slice(&nums))
}

fn checked_shape_len(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| anyhow!("shape {shape:?} element count overflows usize"))
}

/// A loaded `.mlmodelc`.
pub struct Model {
    inner: Retained<MLModel>,
    name: String,
}

impl Model {
    /// Compile-free load of an already-compiled `.mlmodelc` directory.
    pub fn load(path: &Path, units: ComputeUnits) -> Result<Self> {
        if !path.exists() {
            bail!("model {} does not exist", path.display());
        }
        let url = ns_url(path)?;
        // SAFETY: `new` on MLModelConfiguration, then a property setter. Both
        // are plain message sends on a freshly allocated object we own.
        #[expect(
            clippy::multiple_unsafe_ops_per_block,
            reason = "one object, made and set before anything else sees it"
        )]
        let cfg = unsafe {
            let cfg = MLModelConfiguration::new();
            cfg.setComputeUnits(units.to_ml());
            cfg
        };
        // SAFETY: class method with an out-error; the binding turns the
        // Objective-C error convention into a Result for us.
        let inner = unsafe { MLModel::modelWithContentsOfURL_configuration_error(&url, &cfg) }
            .map_err(|e| anyhow!("loading {}: {}", path.display(), err_text(&e)))?;
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| path.display().to_string());
        Ok(Self { inner, name })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Run one prediction. `inputs` maps feature name to array.
    pub fn predict(&self, inputs: &[(&str, &MLMultiArray)]) -> Result<Outputs> {
        let keys: Vec<Retained<NSString>> =
            inputs.iter().map(|(k, _)| NSString::from_str(k)).collect();
        // SAFETY: featureValueWithMultiArray: wraps a live MLMultiArray we
        // own for the duration of the call.
        let vals: Vec<Retained<MLFeatureValue>> = inputs
            .iter()
            .map(|(_, v)| unsafe { MLFeatureValue::featureValueWithMultiArray(v) })
            .collect();
        let key_refs: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
        // MLDictionaryFeatureProvider's initialiser is typed on the erased
        // `AnyObject` value type, so widen the feature values here.
        let val_refs: Vec<&AnyObject> = vals
            .iter()
            .map(|v| {
                let o: &AnyObject = v;
                o
            })
            .collect();
        let dict: Retained<NSDictionary<NSString, AnyObject>> =
            NSDictionary::from_slices(&key_refs, &val_refs);

        // SAFETY: alloc + designated initialiser with an out-error.
        let provider = unsafe {
            MLDictionaryFeatureProvider::initWithDictionary_error(
                MLDictionaryFeatureProvider::alloc(),
                &dict,
            )
        }
        .map_err(|e| anyhow!("{}: building inputs: {}", self.name, err_text(&e)))?;

        let protocol: &ProtocolObject<dyn MLFeatureProvider> = ProtocolObject::from_ref(&*provider);
        // SAFETY: synchronous prediction on a loaded model with a valid
        // feature provider; out-error becomes a Result.
        let out = unsafe { self.inner.predictionFromFeatures_error(protocol) }
            .map_err(|e| anyhow!("{}: predict: {}", self.name, err_text(&e)))?;
        Ok(Outputs {
            inner: out,
            model: self.name.clone(),
        })
    }
}

/// The feature provider a prediction returns.
pub struct Outputs {
    inner: Retained<ProtocolObject<dyn MLFeatureProvider>>,
    model: String,
}

impl Outputs {
    pub fn array(&self, name: &str) -> Result<Retained<MLMultiArray>> {
        let key = NSString::from_str(name);
        // SAFETY: protocol method on a live provider; returns nil for an
        // unknown name, which the binding models as Option.
        let fv = unsafe { self.inner.featureValueForName(&key) }
            .ok_or_else(|| anyhow!("{}: no output feature {name:?}", self.model))?;
        // SAFETY: property read; None when the feature is not a multi-array.
        unsafe { fv.multiArrayValue() }
            .ok_or_else(|| anyhow!("{}: output {name:?} is not a multi-array", self.model))
    }
}

/// Allocate a contiguous Float32 `MLMultiArray` of `shape` and fill it from
/// `data` (row-major, exactly `shape.product()` elements).
pub fn new_f32(shape: &[usize], data: &[f32]) -> Result<Retained<MLMultiArray>> {
    let want = checked_shape_len(shape)?;
    if data.len() != want {
        bail!("shape {shape:?} needs {want} floats, got {}", data.len());
    }
    let ns_shape = shape_array(shape)?;
    // SAFETY: alloc + designated initialiser with an out-error. Contents are
    // uninitialised until we write them below.
    let arr = unsafe {
        MLMultiArray::initWithShape_dataType_error(
            MLMultiArray::alloc(),
            &ns_shape,
            MLMultiArrayDataType::Float32,
        )
    }
    .map_err(|e| anyhow!("allocating f32 {shape:?}: {}", err_text(&e)))?;
    write_strided(&arr, shape, data)?;
    Ok(arr)
}

/// Overwrite the front of a `[1, n]` Float32 array in place: `data` goes to
/// elements `0..data.len()`, and elements `data.len()..zero_until` are set to
/// zero. Elements past `zero_until` are left as they are — the caller knows
/// they are already zero (the recogniser reuses one 240 000
/// sample input array instead of allocating and filling a fresh one for every
/// window, and only re-zeroes the part the previous, longer window dirtied).
pub fn write_row_prefix_f32(arr: &MLMultiArray, data: &[f32], zero_until: usize) -> Result<()> {
    let shape = shape_of(arr);
    if shape.len() != 2 || shape[0] != 1 || shape[1] < 0 {
        bail!("write_row_prefix_f32 needs a [1, n] array, got {shape:?}");
    }
    let n = shape[1] as usize;
    let end = zero_until.max(data.len());
    if end > n {
        bail!("writing {end} elements into a row of {n}");
    }
    let elem = std::mem::size_of::<f32>();
    let err: RefCell<Option<String>> = RefCell::new(None);
    {
        let block = RcBlock::new(
            |ptr: NonNull<c_void>, size: NSInteger, strides: NonNull<NSArray<NSNumber>>| {
                // SAFETY: `strides` is a live NSArray owned by the caller for
                // the duration of the block.
                let strides = ns_numbers(unsafe { strides.as_ref() });
                let raw_step = strides.get(1).copied().unwrap_or(1);
                if size < 0 || raw_step <= 0 {
                    *err.borrow_mut() = Some(format!(
                        "invalid array buffer size {size} or stride {raw_step}"
                    ));
                    return;
                }
                let step = raw_step as usize;
                let need = if end == 0 {
                    Some(0usize)
                } else {
                    (end - 1)
                        .checked_mul(step)
                        .and_then(|o| o.checked_add(1))
                        .and_then(|e| e.checked_mul(elem))
                };
                if need.is_none_or(|need| (size as usize) < need) {
                    *err.borrow_mut() = Some(format!(
                        "array buffer is {size} bytes, too small for {end} elements at stride {step}"
                    ));
                    return;
                }
                let dst = ptr.as_ptr() as *mut f32;
                if step == 1 {
                    // SAFETY: `end` elements fit in the buffer (checked
                    // above); `data` is a valid slice of `data.len() <= end`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
                        std::ptr::write_bytes(dst.add(data.len()), 0, end - data.len());
                    }
                } else {
                    for i in 0..end {
                        let v = data.get(i).copied().unwrap_or(0.0);
                        // SAFETY: `i * step < extent`, inside the buffer.
                        unsafe { *dst.add(i * step) = v };
                    }
                }
            },
        );
        // SAFETY: the handler runs synchronously before this call returns.
        unsafe { arr.getMutableBytesWithHandler(&block) };
    }
    match err.into_inner() {
        Some(e) => bail!(e),
        None => Ok(()),
    }
}

/// Same for Int32.
pub fn new_i32(shape: &[usize], data: &[i32]) -> Result<Retained<MLMultiArray>> {
    let want = checked_shape_len(shape)?;
    if data.len() != want {
        bail!("shape {shape:?} needs {want} ints, got {}", data.len());
    }
    let ns_shape = shape_array(shape)?;
    // SAFETY: as in `new_f32`.
    let arr = unsafe {
        MLMultiArray::initWithShape_dataType_error(
            MLMultiArray::alloc(),
            &ns_shape,
            MLMultiArrayDataType::Int32,
        )
    }
    .map_err(|e| anyhow!("allocating i32 {shape:?}: {}", err_text(&e)))?;
    write_strided(&arr, shape, data)?;
    Ok(arr)
}

fn ns_numbers(a: &NSArray<NSNumber>) -> Vec<isize> {
    a.iter().map(|n| n.as_isize()).collect()
}

/// Row-major strides for `shape`, in elements.
fn contiguous_strides(shape: &[isize]) -> Option<Vec<isize>> {
    let mut s = vec![1isize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        let next = shape[i + 1];
        if next < 0 {
            return None;
        }
        s[i] = s[i + 1].checked_mul(next)?;
    }
    Some(s)
}

/// Largest element offset the array's own strides can address, plus one (`None` on negative/overflow/rank mismatch).
pub fn checked_strided_extent(shape: &[isize], strides: &[isize]) -> Option<usize> {
    if shape.len() != strides.len() {
        return None;
    }
    let mut empty = false;
    let mut last = 0usize;
    for (&d, &st) in shape.iter().zip(strides) {
        if d < 0 || st < 0 {
            return None;
        }
        if d == 0 {
            empty = true;
            continue;
        }
        let span = (d as usize - 1).checked_mul(st as usize)?;
        last = last.checked_add(span)?;
    }
    if empty || shape.is_empty() {
        Some(0)
    } else {
        last.checked_add(1)
    }
}

/// Walk every logical element of `shape` in row-major order, yielding the
/// physical element offset each one sits at under `strides`.
fn for_each_offset(shape: &[isize], strides: &[isize], mut f: impl FnMut(usize, usize)) {
    let Some(n) = shape.iter().try_fold(1usize, |acc, &d| {
        usize::try_from(d).ok().and_then(|u| acc.checked_mul(u))
    }) else {
        return;
    };
    if n == 0 {
        return;
    }
    let rank = shape.len();
    let mut idx = vec![0usize; rank];
    for logical in 0..n {
        let off: usize = idx
            .iter()
            .zip(strides)
            .map(|(&i, &s)| i * (s as usize))
            .sum();
        f(logical, off);
        // Increment the odometer, last axis fastest.
        for k in (0..rank).rev() {
            idx[k] += 1;
            if idx[k] < shape[k] as usize {
                break;
            }
            idx[k] = 0;
        }
    }
}

/// Copy `data` into an array we just allocated, honouring whatever strides
/// CoreML reports for it.
///
/// CoreML documents `initWithShape:dataType:error:` as first-major
/// contiguous, but it also documents that the buffer handed to the block may
/// have *different* strides from the array's, so the block's strides are the
/// authority. A padded last axis is common on Apple silicon (the ANE aligns
/// rows), so this cannot assume a flat memcpy.
fn write_strided<T: Copy>(arr: &MLMultiArray, shape: &[usize], data: &[T]) -> Result<()> {
    let shape: Vec<isize> = shape
        .iter()
        .map(|&d| isize::try_from(d).map_err(|_too_large| anyhow!("shape dim {d} overflows isize")))
        .collect::<Result<_>>()?;
    let elem = std::mem::size_of::<T>();
    // The block is an `Fn`, so the one piece of state it reports back through
    // lives behind a cell.
    let err: RefCell<Option<String>> = RefCell::new(None);
    {
        let block = RcBlock::new(
            |ptr: NonNull<c_void>, size: NSInteger, strides: NonNull<NSArray<NSNumber>>| {
                // SAFETY: `strides` is a live NSArray owned by the caller for
                // the duration of the block.
                let strides = ns_numbers(unsafe { strides.as_ref() });
                let need = checked_strided_extent(&shape, &strides)
                    .and_then(|extent| extent.checked_mul(elem));
                if size < 0 || need.is_none_or(|need| (size as usize) < need) {
                    *err.borrow_mut() = Some(format!(
                        "array buffer is {size} bytes, too small for shape {shape:?} strides {strides:?}"
                    ));
                    return;
                }
                let dst = ptr.as_ptr() as *mut T;
                for_each_offset(&shape, &strides, |logical, off| {
                    // SAFETY: `off` is within `extent`, which we have just
                    // checked fits inside the `size` bytes CoreML handed us,
                    // and `logical` is within `data` (checked by the caller).
                    unsafe { *dst.add(off) = data[logical] };
                });
            },
        );
        // SAFETY: the handler runs synchronously before this call returns,
        // so the borrows of `err`, `shape` and `data` are live throughout.
        unsafe { arr.getMutableBytesWithHandler(&block) };
    }
    match err.into_inner() {
        Some(e) => bail!(e),
        None => Ok(()),
    }
}

/// Shape of an array, as reported by CoreML.
pub fn shape_of(arr: &MLMultiArray) -> Vec<isize> {
    // SAFETY: property read on a live array.
    let shape = unsafe { arr.shape() };
    ns_numbers(&shape)
}

/// Number of scalars in an array.
pub fn count(arr: &MLMultiArray) -> usize {
    // SAFETY: property read on a live array.
    let n = unsafe { arr.count() };
    usize::try_from(n).unwrap_or(0)
}

/// Read a whole Float32 array out in row-major order, undoing any stride
/// padding CoreML applied.
pub fn read_f32(arr: &MLMultiArray) -> Result<Vec<f32>> {
    read_strided::<f32>(arr, MLMultiArrayDataType::Float32, "f32")
}

/// Read a whole Int32 array out.
pub fn read_i32(arr: &MLMultiArray) -> Result<Vec<i32>> {
    read_strided::<i32>(arr, MLMultiArrayDataType::Int32, "i32")
}

fn read_strided<T: Copy + Default>(
    arr: &MLMultiArray,
    expected_dtype: MLMultiArrayDataType,
    label: &str,
) -> Result<Vec<T>> {
    // SAFETY: property read on a live MLMultiArray.
    let actual_dtype = unsafe { arr.dataType() };
    if actual_dtype != expected_dtype {
        bail!(
            "{label} output has unexpected MLMultiArrayDataType {:?} (expected {:?})",
            actual_dtype,
            expected_dtype
        );
    }
    let shape = shape_of(arr);
    // SAFETY: property reads on a live array.
    let arr_strides_r = unsafe { arr.strides() };
    let arr_strides = ns_numbers(&arr_strides_r);
    let n = shape
        .iter()
        .try_fold(1usize, |acc, &d| {
            usize::try_from(d).ok().and_then(|u| acc.checked_mul(u))
        })
        .ok_or_else(|| anyhow!("{label} output has invalid shape {shape:?}"))?;
    let elem = std::mem::size_of::<T>();
    if n.checked_mul(elem)
        .is_none_or(|bytes| bytes > MAX_MULTIARRAY_BYTES)
    {
        bail!("{label} output shape {shape:?} exceeds {MAX_MULTIARRAY_BYTES}-byte limit");
    }
    let out: RefCell<Vec<T>> = RefCell::new(vec![T::default(); n]);
    let err: RefCell<Option<String>> = RefCell::new(None);
    {
        let block = RcBlock::new(|ptr: NonNull<c_void>, size: NSInteger| {
            // `getBytesWithHandler:` does not pass strides, so the array's
            // own strides describe this buffer.
            let strides = if arr_strides.len() == shape.len() {
                Some(arr_strides.clone())
            } else {
                contiguous_strides(&shape)
            };
            let need = strides
                .as_ref()
                .and_then(|s| checked_strided_extent(&shape, s))
                .and_then(|extent| extent.checked_mul(elem));
            if size < 0 || need.is_none_or(|need| (size as usize) < need) {
                *err.borrow_mut() = Some(format!(
                    "{label} output is {size} bytes, too small for shape {shape:?} strides {strides:?}"
                ));
                return;
            }
            let strides = strides.unwrap_or_default();
            let src = ptr.as_ptr() as *const T;
            let mut dst = out.borrow_mut();
            for_each_offset(&shape, &strides, |logical, off| {
                // SAFETY: `off` is within `extent`, checked above against the
                // `size` bytes CoreML handed us; `logical` indexes `dst`,
                // which was sized to the shape's element count.
                dst[logical] = unsafe { *src.add(off) };
            });
        });
        // SAFETY: the handler runs synchronously before this call returns.
        unsafe { arr.getBytesWithHandler(&block) };
    }
    match err.into_inner() {
        Some(e) => bail!(e),
        None => Ok(out.into_inner()),
    }
}

/// Per-model op placement, from `MLComputePlan`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ModelPlacement {
    pub model: String,
    /// Every operation in the program's `main` function, const ops included.
    pub ops_total: usize,
    /// Operations whose *preferred* device is the Apple Neural Engine.
    pub ops_ane: usize,
    /// Operations whose preferred device is the GPU. Must be 0 for this crate.
    pub ops_gpu: usize,
    /// Operations whose preferred device is the CPU.
    pub ops_cpu: usize,
    /// Operations CoreML reports no device usage for (constants and the like).
    pub ops_unassigned: usize,
    /// Whether the ANE appears anywhere in any op's *supported* device set.
    pub ane_supported_anywhere: bool,
    /// Whether the GPU appears anywhere in any op's supported device set.
    pub gpu_supported_anywhere: bool,
    /// Neural Engine core count, when the plan exposed an ANE device.
    pub ane_cores: Option<isize>,
}

/// Ask CoreML where it would run each operation of a compiled model.
///
/// `MLComputePlan.loadContentsOfURL:configuration:completionHandler:` is
/// asynchronous, so this blocks on a channel until the handler fires.
pub fn placement(path: &Path, units: ComputeUnits) -> Result<ModelPlacement> {
    let url = ns_url(path)?;
    // SAFETY: as in `Model::load`.
    #[expect(
        clippy::multiple_unsafe_ops_per_block,
        reason = "one object, made and set before anything else sees it"
    )]
    let cfg = unsafe {
        let cfg = MLModelConfiguration::new();
        cfg.setComputeUnits(units.to_ml());
        cfg
    };

    let (tx, rx) = mpsc::channel::<std::result::Result<usize, String>>();
    let block = RcBlock::new(move |plan: *mut MLComputePlan, err: *mut NSError| {
        if let Some(p) = NonNull::new(plan) {
            // SAFETY: the handler owns an autoreleased +0 reference valid
            // only inside the block, so retain it before letting it escape
            // to the waiting thread. `Retained::retain` performs that
            // `objc_retain`; `into_raw` then hands us a +1 pointer we
            // reconstruct (and so release) exactly once below.
            let retained: Retained<MLComputePlan> =
                unsafe { Retained::retain(p.as_ptr()) }.expect("non-null MLComputePlan");
            let raw = Retained::into_raw(retained) as usize;
            if tx.send(Ok(raw)).is_err() {
                // SAFETY: receiver timed out and dropped; reclaim our +1 pointer to avoid leaking.
                unsafe {
                    drop(Retained::from_raw(raw as *mut MLComputePlan));
                }
            }
        } else if let Some(e) = NonNull::new(err) {
            // SAFETY: same +0 borrow rule; we only read a string out of it.
            let msg = unsafe { err_text(e.as_ref()) };
            #[expect(clippy::let_underscore_must_use, reason = "the receiver may be gone")]
            let _ = tx.send(Err(msg));
        } else {
            #[expect(clippy::let_underscore_must_use, reason = "the receiver may be gone")]
            let _ = tx.send(Err(
                "compute plan returned neither a plan nor an error".into()
            ));
        }
    });
    // SAFETY: class method; the block is retained by CoreML for the duration
    // of the asynchronous load and invoked exactly once.
    unsafe { MLComputePlan::loadContentsOfURL_configuration_completionHandler(&url, &cfg, &block) };

    let raw = rx
        .recv_timeout(PLACEMENT_TIMEOUT)
        .context("waiting for MLComputePlan")?
        .map_err(|e| anyhow!("compute plan for {}: {e}", path.display()))?;
    // SAFETY: `raw` is the +1 pointer produced by `Retained::into_raw` in the
    // handler above, handed over exactly once.
    let plan: Retained<MLComputePlan> =
        unsafe { Retained::from_raw(raw as *mut MLComputePlan) }.expect("non-null plan");

    let model_name = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string());

    // SAFETY: property reads walking the model structure the plan owns.
    let ops = unsafe {
        let structure = plan.modelStructure();
        let program = structure
            .program()
            .ok_or_else(|| anyhow!("{model_name} is not an mlProgram; no op-level placement"))?;
        let functions = program.functions();
        let main = NSString::from_str("main");
        let f = functions
            .objectForKey(&main)
            .ok_or_else(|| anyhow!("{model_name}: program has no `main` function"))?;
        f.block().operations()
    };

    let mut p = ModelPlacement {
        model: model_name,
        ops_total: ops.len(),
        ops_ane: 0,
        ops_gpu: 0,
        ops_cpu: 0,
        ops_unassigned: 0,
        ane_supported_anywhere: false,
        gpu_supported_anywhere: false,
        ane_cores: None,
    };

    for op in ops.iter() {
        // SAFETY: querying the plan for an operation it owns; nil when the
        // usage cannot be determined (constants), modelled as Option.
        let usage = unsafe { plan.computeDeviceUsageForMLProgramOperation(&op) };
        let Some(usage) = usage else {
            p.ops_unassigned += 1;
            continue;
        };
        // SAFETY: property reads on a live device-usage object.
        unsafe {
            for dev in usage.supportedComputeDevices().iter() {
                match classify(&dev) {
                    Device::Ane(cores) => {
                        p.ane_supported_anywhere = true;
                        if p.ane_cores.is_none() {
                            p.ane_cores = Some(cores);
                        }
                    }
                    Device::Gpu => p.gpu_supported_anywhere = true,
                    Device::Cpu | Device::Other => {}
                }
            }
            match classify(&usage.preferredComputeDevice()) {
                Device::Ane(cores) => {
                    p.ops_ane += 1;
                    if p.ane_cores.is_none() {
                        p.ane_cores = Some(cores);
                    }
                }
                Device::Gpu => p.ops_gpu += 1,
                Device::Cpu => p.ops_cpu += 1,
                Device::Other => p.ops_unassigned += 1,
            }
        }
    }
    Ok(p)
}

enum Device {
    Ane(isize),
    Gpu,
    Cpu,
    Other,
}

/// Identify a compute device by its concrete class.
///
/// # Safety
/// `dev` must be a live `id<MLComputeDevice>`.
unsafe fn classify(dev: &ProtocolObject<dyn objc2_core_ml::MLComputeDeviceProtocol>) -> Device {
    use objc2::runtime::AnyObject;
    let obj: &AnyObject = dev.as_ref();
    let cls = obj.class().name().to_string_lossy().to_string();
    if cls.contains("NeuralEngine") {
        let cores = obj
            .downcast_ref::<MLNeuralEngineComputeDevice>()
            // SAFETY: a plain property read on the live device `downcast_ref` just checked.
            .map(|ne| unsafe { ne.totalCoreCount() })
            .unwrap_or(0);
        Device::Ane(cores)
    } else if cls.contains("GPU") {
        Device::Gpu
    } else if cls.contains("CPU") {
        Device::Cpu
    } else {
        Device::Other
    }
}
