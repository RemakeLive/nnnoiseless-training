//! Read one 20 s clip of interleaved (clean, noisy) i16le pairs on stdin.
//! Emit 2000 rows of (42 features, 22 gains, VAD) in little-endian f32.
use nnnoiseless::{DenoiseFeatures, FRAME_SIZE};
use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let mut clean = DenoiseFeatures::new();
    let mut noisy = DenoiseFeatures::new();
    let mut pcm = [0u8; 4 * FRAME_SIZE];
    let mut samples = [0.0; FRAME_SIZE];
    for _ in 0..2000 {
        input.read_exact(&mut pcm)?;
        for (channel, dsp) in [&mut clean, &mut noisy].into_iter().enumerate() {
            let offset = 2 * channel;
            for (sample, pair) in samples.iter_mut().zip(pcm.chunks_exact(4)) {
                *sample = i16::from_le_bytes([pair[offset], pair[offset + 1]]) as f32;
            }
            dsp.shift_and_filter_input(&samples);
        }
        clean.compute_frame_features();
        let silent = noisy.compute_frame_features();
        for x in noisy.features() {
            output.write_all(&x.to_le_bytes())?;
        }
        for (&s, &m) in clean.band_energies().iter().zip(noisy.band_energies()) {
            let gain = if silent || m < 0.01 {
                -1.0 // Unreliable target, excluded from loss.
            } else {
                (s / m).sqrt().min(1.0)
            };
            output.write_all(&gain.to_le_bytes())?;
        }
        // Soft activity label from the same high-passed, windowed clean frame.
        let energy = clean.band_energies().iter().sum::<f32>();
        let vad = if silent {
            -1.0 // DenoiseState also skips the recurrent update.
        } else {
            ((energy.max(1.0).log10() - 2.0) / 2.0).clamp(0.0, 1.0)
        };
        output.write_all(&vad.to_le_bytes())?;
    }
    output.flush()
}
