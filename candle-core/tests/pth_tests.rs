/// Regression test for pth files not loading on Windows.
#[test]
fn test_pth() {
    let tensors = candle_core::pickle::PthTensors::new("tests/test.pt", None).unwrap();
    tensors.get("test").unwrap().unwrap();
}

#[test]
fn test_pth_with_key() {
    let tensors =
        candle_core::pickle::PthTensors::new("tests/test_with_key.pt", Some("model_state_dict"))
            .unwrap();
    tensors.get("test").unwrap().unwrap();
}

#[test]
fn test_pth_fortran_contiguous() {
    let tensors =
        candle_core::pickle::PthTensors::new("tests/fortran_tensor_3d.pth", None).unwrap();
    let tensor = tensors.get("tensor_fortran").unwrap().unwrap();

    assert_eq!(tensor.dims3().unwrap(), (2, 3, 4));

    assert_eq!(
        tensor.to_vec3::<i64>().unwrap(),
        [
            [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
            [[13, 14, 15, 16], [17, 18, 19, 20], [21, 22, 23, 24]]
        ]
    );
}

/// Pickle memoizes a container while it is still empty and fills it afterwards, so a later
/// reference to the same container must see its final contents.
#[test]
fn test_pickle_shared_containers() {
    use candle_core::pickle::{Object, Stack};

    // Output of `pickle.dumps({"model": d, "ema": d, "l1": l, "l2": l}, protocol=2)`
    // with `d = {"w": 1}` and `l = [2]`.
    let data: &[u8] = b"\x80\x02}q\x00(X\x05\x00\x00\x00modelq\x01}q\x02X\x01\x00\x00\x00wq\x03K\x01sX\x03\x00\x00\x00emaq\x04h\x02X\x02\x00\x00\x00l1q\x05]q\x06K\x02aX\x02\x00\x00\x00l2q\x07h\x06u.";
    let mut stack = Stack::empty();
    stack.read_loop(&mut std::io::Cursor::new(data)).unwrap();
    let dict = stack.finalize().unwrap().dict().unwrap();
    let get = |key: &str| {
        dict.iter()
            .find(|(k, _)| k == &Object::Unicode(key.to_string()))
            .map(|(_, v)| v.clone())
            .unwrap()
    };
    let d = Object::Dict(vec![(Object::Unicode("w".to_string()), Object::Int(1))]);
    let l = Object::List(vec![Object::Int(2)]);
    assert_eq!(get("model"), d);
    assert_eq!(get("ema"), d);
    assert_eq!(get("l1"), l);
    assert_eq!(get("l2"), l);
}
