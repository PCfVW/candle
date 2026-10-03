//! `index_add` on cuda routes a small destination dimension to a kernel with one thread per
//! DESTINATION element (`index_add_small_dst` in indexing.cu) instead of one per (left, right)
//! pair walking every id. Both kernels, and the cpu backend, start from the destination value and
//! add in id order, so the result must be BIT-IDENTICAL across all three: the speed changes, no
//! number does.

#![cfg(feature = "cuda")]

use candle_core::{Device, Result, Tensor};

/// Deterministic, sign-varied values: no RNG in the test.
fn values(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32) * 0.618 + seed).sin() * 3.0)
        .collect()
}

#[test]
fn index_add_small_destination_matches_cpu_bitwise() -> Result<()> {
    let Ok(cuda) = Device::new_cuda(0) else {
        println!("no CUDA device: skipped");
        return Ok(());
    };
    // (left, destination rows, ids, right):
    //   an embedding backward at the canvas trainer's batch 128 (63-token vocabulary, 384 wide);
    //   a ragged one (right not a multiple of the 128-thread block, ids across a 1024 chunk);
    //   left > 1 (the grid's z dimension);
    //   a destination above the 1024-row threshold, which keeps the original kernel.
    for (left, dst, n_ids, right) in [
        (1, 63, 30_720, 384),
        (1, 5, 1_500, 45),
        (3, 7, 2_100, 33),
        (1, 1_500, 3_000, 20),
    ] {
        // Repeated ids in a scrambled order, and every 97th masked (u32::MAX is skipped).
        let ids: Vec<u32> = (0..n_ids)
            .map(|j| {
                if j % 97 == 13 {
                    u32::MAX
                } else {
                    ((j * 7919 + j / 3) % dst) as u32
                }
            })
            .collect();
        let src = values(left * n_ids * right, 0.3);
        let init = values(left * dst * right, 1.7);
        let run = |dev: &Device| -> Result<Vec<f32>> {
            let ids = Tensor::from_vec(ids.clone(), n_ids, dev)?;
            let src = Tensor::from_vec(src.clone(), (left, n_ids, right), dev)?;
            let dst0 = Tensor::from_vec(init.clone(), (left, dst, right), dev)?;
            dst0.index_add(&ids, &src, 1)?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        let (on_cuda, on_cpu) = (run(&cuda)?, run(&Device::Cpu)?);
        assert_eq!(on_cuda.len(), on_cpu.len());
        for (i, (a, b)) in on_cuda.iter().zip(on_cpu.iter()).enumerate() {
            assert!(
                a.to_bits() == b.to_bits(),
                "({left}, {dst}, {n_ids}, {right}) index_add [{i}]: cuda {a} vs cpu {b}"
            );
        }
    }
    Ok(())
}
