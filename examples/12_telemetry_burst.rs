//! Telemetry link with burst errors (motorsport, remote monitoring): why a
//! Reed-Solomon code is interleaved.
//!
//! The same 80-byte burst destroys an uninterleaved frame and is fully repaired
//! at depth 5, where each codeword sees only 16 bad bytes, its limit: one more
//! would be too many. The depth-5 frame is also five times longer (1275 bytes,
//! 160 of them parity), and all of it must arrive before decoding. A product
//! also needs framing, randomisation and a CRC over the data.
//!
//! `cargo run --release --example 12_telemetry_burst`

use syndrome::{CcsdsReedSolomon, FecError};

const BURST: std::ops::Range<usize> = 40..120;

fn send(depth: usize) -> Result<bool, FecError> {
    let code = CcsdsReedSolomon::new(depth)?;
    let data: Vec<u8> = (0..code.data_len()).map(|i| (i * 41 + 17) as u8).collect();
    let mut frame = vec![0u8; code.block_len()];
    code.encode(&data, &mut frame)?;
    frame[BURST].iter_mut().for_each(|byte| *byte ^= 0xA5);
    Ok(code.decode(&mut frame).is_ok() && frame[..data.len()] == data[..])
}

fn main() -> Result<(), FecError> {
    for depth in [1, 5] {
        let recovered = send(depth)?;
        println!(
            "depth {depth}: {}-byte burst, recovered: {recovered}",
            BURST.len()
        );
        assert_eq!(recovered, depth == 5);
    }
    Ok(())
}
