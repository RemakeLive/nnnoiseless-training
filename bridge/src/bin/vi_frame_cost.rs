//! Time the actual mono process_frame call on raw 48 kHz validation audio.
use nnnoiseless::{DenoiseState, RnnModel, FRAME_SIZE};
use std::hint::black_box;
use std::io::{self, Read};
use std::time::Instant;

fn main() -> io::Result<()> {
    let path = std::env::args_os().nth(1).expect("expected model file");
    let bytes = std::fs::read(path)?;
    let model = RnnModel::from_bytes(&bytes).expect("invalid model");
    let mut state = DenoiseState::with_model(&model);
    let mut raw = Vec::new();
    io::stdin().read_to_end(&mut raw)?;
    assert_eq!(raw.len() % (FRAME_SIZE * 2), 0);
    let samples: Vec<_> = raw
        .chunks_exact(2)
        .map(|x| i16::from_le_bytes([x[0], x[1]]) as f32)
        .collect();
    let mut out = [0.; FRAME_SIZE];
    for frame in samples.chunks_exact(FRAME_SIZE).take(100) {
        state.process_frame(&mut out, frame);
    }
    state.reset();
    let mut ns = Vec::with_capacity(samples.len() / FRAME_SIZE);
    for frame in samples.chunks_exact(FRAME_SIZE) {
        let begin = Instant::now();
        black_box(state.process_frame(&mut out, frame));
        black_box(&out);
        ns.push(begin.elapsed().as_nanos());
    }
    for value in ns {
        println!("{value}");
    }
    Ok(())
}
