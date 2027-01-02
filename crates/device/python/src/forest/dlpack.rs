//! Transfer private device snapshots using the DLPack Python protocol.
//! Keep the ABI and capsule lifetime independent of the tree and Python.
//! See <https://dmlc.github.io/dlpack/latest/python_spec.html>.

use arbolearn_device::cuda::CudaMatrix;
use pyo3::{exceptions::PyBufferError, ffi, prelude::*};
use std::{ffi::c_void, sync::Mutex};

const CUDA: i32 = 2;
const FLOAT: u8 = 2;
const IS_COPIED: u64 = 1 << 1;

// C ABI shared by DLPack 0.8 and 1.0. CUDA ordinals, element strides,
// and dimensions describe the logical allocation, excluding page padding.
#[repr(C)]
struct Device {
    kind: i32,
    id: i32,
}

#[repr(C)]
struct DataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
struct Array {
    data: *mut c_void,
    device: Device,
    ndim: i32,
    dtype: DataType,
    shape: *mut i64,
    strides: *mut i64,
    offset: u64,
}

#[repr(C)]
struct Legacy {
    array: Array,
    context: *mut c_void,
    release: unsafe extern "C" fn(*mut Self),
}

#[repr(C)]
struct Versioned {
    major: u32,
    minor: u32,
    context: *mut c_void,
    release: unsafe extern "C" fn(*mut Self),
    flags: u64,
    array: Array,
}

struct Storage {
    _matrix: CudaMatrix<f64>,
    shape: [i64; 2],
    strides: [i64; 2],
}

// Either a consumer or the original capsule calls the deleter, once.
// Neither path needs the Python interpreter to drop the CUDA allocation.
unsafe extern "C" fn legacy_drop(header: *mut Legacy) {
    // SAFETY: The producer transfers both boxes together in capsule().
    unsafe {
        let header = Box::from_raw(header);
        drop(Box::from_raw(header.context.cast::<Storage>()));
    }
}

unsafe extern "C" fn versioned_drop(header: *mut Versioned) {
    // SAFETY: Same ownership as legacy_drop, with the versioned header.
    unsafe {
        let header = Box::from_raw(header);
        drop(Box::from_raw(header.context.cast::<Storage>()));
    }
}

unsafe extern "C" fn capsule_drop(obj: *mut ffi::PyObject) {
    // SAFETY: CPython passes a live capsule. A consumer renames it before
    // taking responsibility for the deleter. Ignore both consumed names.
    unsafe {
        if ffi::PyCapsule_IsValid(obj, c"dltensor".as_ptr()) != 0 {
            legacy_drop(ffi::PyCapsule_GetPointer(obj, c"dltensor".as_ptr()).cast());
        } else if ffi::PyCapsule_IsValid(obj, c"dltensor_versioned".as_ptr()) != 0 {
            versioned_drop(ffi::PyCapsule_GetPointer(obj, c"dltensor_versioned".as_ptr()).cast());
        }
    }
}

#[pyclass(frozen, module = "arbolearn_native._native", name = "CudaTensor")]
pub(crate) struct Tensor {
    matrix: Mutex<Option<CudaMatrix<f64>>>,
    device: i32,
    shape: [i64; 2],
    scalar: bool,
}

pub(crate) fn pair(
    matrices: Option<(CudaMatrix<f64>, CudaMatrix<f64>)>,
    scalar: bool,
) -> PyResult<(Tensor, Tensor)> {
    let (policy, values) =
        matrices.ok_or_else(|| PyBufferError::new_err("expected CUDA decisions"))?;
    Ok((Tensor::new(policy, false)?, Tensor::new(values, scalar)?))
}

impl Tensor {
    fn new(matrix: CudaMatrix<f64>, scalar: bool) -> PyResult<Self> {
        let (rows, columns) = matrix.shape();
        if scalar && columns != 1 {
            return Err(PyBufferError::new_err("a scalar value needs one column"));
        }
        Ok(Self {
            shape: [rows.try_into()?, columns.try_into()?],
            device: matrix.device().try_into()?,
            scalar,
            matrix: Mutex::new(Some(matrix)),
        })
    }

    fn capsule<'py>(
        &self,
        py: Python<'py>,
        matrix: CudaMatrix<f64>,
        versioned: bool,
        copied: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let address = usize::try_from(matrix.device_ptr())?;
        let [_, width] = self.shape;
        let storage = Box::into_raw(Box::new(Storage {
            _matrix: matrix,
            shape: self.shape,
            strides: [width, 1],
        }));
        // SAFETY: storage is a stable, live allocation until the deleter.
        // The address is a CUDA device pointer, never dereferenced by Rust.
        unsafe {
            let array = Array {
                data: address as *mut c_void,
                device: Device {
                    kind: CUDA,
                    id: self.device,
                },
                ndim: if self.scalar { 1 } else { 2 },
                dtype: DataType {
                    code: FLOAT,
                    bits: 64,
                    lanes: 1,
                },
                shape: (&raw mut (*storage).shape).cast(),
                strides: (&raw mut (*storage).strides).cast(),
                offset: 0,
            };
            let context = storage.cast();
            let (header, name) = if versioned {
                let header = Versioned {
                    major: 1,
                    minor: 0,
                    context,
                    release: versioned_drop,
                    flags: if copied { IS_COPIED } else { 0 },
                    array,
                };
                (
                    Box::into_raw(Box::new(header)).cast(),
                    c"dltensor_versioned",
                )
            } else {
                let header = Legacy {
                    array,
                    context,
                    release: legacy_drop,
                };
                (Box::into_raw(Box::new(header)).cast(), c"dltensor")
            };
            // On success the capsule owns both boxes until consumption. On
            // failure there is no capsule destructor, so reclaim them here.
            let object = ffi::PyCapsule_New(header, name.as_ptr(), Some(capsule_drop));
            if object.is_null() {
                if versioned {
                    versioned_drop(header.cast());
                } else {
                    legacy_drop(header.cast());
                }
            }
            Bound::from_owned_ptr_or_err(py, object)
        }
    }
}

#[pymethods]
impl Tensor {
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        pyo3::types::PyTuple::new(
            py,
            self.shape.into_iter().take(if self.scalar { 1 } else { 2 }),
        )
    }

    fn __dlpack_device__(&self) -> (i32, i32) {
        (CUDA, self.device)
    }

    #[pyo3(signature = (stream=None, *, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<i64>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // The producer completed the private copy before issuing this
        // object, including for a consumer that requests no synchronization.
        if stream.is_some_and(|id| id < -1 || id == 0) {
            return Err(PyBufferError::new_err("invalid CUDA stream"));
        }
        if dl_device.is_some_and(|device| device != self.__dlpack_device__()) {
            return Err(PyBufferError::new_err(
                "cannot move the export to another device",
            ));
        }
        let copied = copy == Some(true);
        if copied && stream == Some(-1) {
            return Err(PyBufferError::new_err(
                "a new copy requires synchronization",
            ));
        }
        let unavailable = || PyBufferError::new_err("unavailable CUDA export");
        let matrix = if copied {
            // Acquire and release the mutex while detached so a second
            // Python thread can never wait for a lock held across reattach.
            py.detach(|| {
                self.matrix
                    .lock()
                    .map_err(|_| unavailable())?
                    .as_ref()
                    .map(CudaMatrix::try_copy)
                    .transpose()
                    .map_err(super::error)
            })?
        } else {
            self.matrix.lock().map_err(|_| unavailable())?.take()
        }
        .ok_or_else(|| PyBufferError::new_err("DLPack export already consumed"))?;
        self.capsule(
            py,
            matrix,
            max_version.is_some_and(|(major, _)| major >= 1),
            copied,
        )
    }
}
