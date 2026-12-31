//! Counts heap allocations on the decode paths a real-time link would use.
//! One test only: the counter is global to the process.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use syndrome::{CcsdsReedSolomon, ViterbiDecoder};

struct Counting;
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call is forwarded unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::SeqCst);
        // SAFETY: the caller's contract is passed straight through.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System.alloc` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn warm_viterbi_and_ccsds_decoding_do_not_allocate() {
    let viterbi = ViterbiDecoder::new(7).unwrap();
    let info: Vec<u8> = (0..500).map(|i| u8::from(i % 3 == 0)).collect();
    let coded = viterbi.encode(&info);
    let llr: Vec<f32> = coded.iter().map(|&b| 1.0 - 2.0 * f32::from(b)).collect();
    let rs = CcsdsReedSolomon::new(5).unwrap();
    let mut frame = vec![0u8; rs.block_len()];
    rs.encode(&vec![7u8; rs.data_len()], &mut frame).unwrap();

    let mut out = Vec::new();
    viterbi.decode_soft_into(&llr, &mut out);
    let before = ALLOCATIONS.load(Ordering::SeqCst);
    for _ in 0..8 {
        viterbi.decode_soft_into(&llr, &mut out);
        assert_eq!(out, info);
        viterbi.decode_hard_into(&coded, &mut out);
        assert_eq!(out, info);
        frame[40..120].iter_mut().for_each(|byte| *byte ^= 0xA5);
        assert_eq!(rs.decode(&mut frame).unwrap(), 80);
    }
    assert_eq!(ALLOCATIONS.load(Ordering::SeqCst), before);
}
