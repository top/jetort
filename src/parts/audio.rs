//! Audio in: container decoding, resampling and log-mel features.

use std::f32::consts::PI;

/// Decodes raw binary bytes from an uploaded audio container (WAV RIFF) into mono 16kHz f32 PCM samples.
/// If raw float samples are already provided, it validates and returns them.
pub fn decode_audio_to_pcm(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.is_empty() {
        return Ok(Vec::new());
    }

    // Check if it's a RIFF WAVE file
    if bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return parse_wav(bytes);
    }

    // If it's raw 16-bit PCM bytes (e.g. without header)
    if bytes.len().is_multiple_of(2) && bytes.len() >= 320 {
        let mut pcm = Vec::with_capacity(bytes.len() / 2);
        for chunk in bytes.as_chunks::<2>().0 {
            let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
            pcm.push(sample as f32 / 32768.0);
        }
        return Ok(pcm);
    }

    Err("Unsupported audio format. Please provide a standard PCM WAV audio file.".to_string())
}

/// Lightweight, zero-dependency 16-bit / 32-bit RIFF WAV parser
fn parse_wav(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let mut offset = 12; // Skip "RIFF" (4) + size (4) + "WAVE" (4)
    let len = bytes.len();

    let mut channels: u16 = 1;
    let mut sample_rate: u32 = 16000;
    let mut bits_per_sample: u16 = 16;
    let mut audio_format: u16 = 1; // 1 = PCM, 3 = IEEE Float
    let mut pcm_data: Option<&[u8]> = None;

    while offset + 8 <= len {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        offset += 8;

        if chunk_id == b"fmt " && offset + chunk_size <= len {
            if chunk_size >= 16 {
                audio_format = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
                channels = u16::from_le_bytes([bytes[offset + 2], bytes[offset + 3]]);
                sample_rate = u32::from_le_bytes([
                    bytes[offset + 4],
                    bytes[offset + 5],
                    bytes[offset + 6],
                    bytes[offset + 7],
                ]);
                bits_per_sample = u16::from_le_bytes([bytes[offset + 14], bytes[offset + 15]]);
            }
        } else if chunk_id == b"data" {
            let data_end = (offset + chunk_size).min(len);
            pcm_data = Some(&bytes[offset..data_end]);
            break;
        }

        offset += chunk_size;
    }

    let raw_data = pcm_data.ok_or_else(|| "WAV missing 'data' subchunk".to_string())?;
    let ch = channels as usize;
    if ch == 0 {
        return Err("Invalid WAV: 0 channels".to_string());
    }
    if !SAMPLE_RATES.contains(&sample_rate) {
        return Err(format!("Invalid WAV: sample rate {sample_rate} Hz"));
    }

    let mut mono_samples = Vec::new();

    if audio_format == 1 && bits_per_sample == 16 {
        // 16-bit PCM integer
        let bytes_per_frame = ch * 2;
        let num_frames = raw_data.len() / bytes_per_frame;
        mono_samples.reserve(num_frames);

        for f in 0..num_frames {
            let frame_offset = f * bytes_per_frame;
            let mut sum = 0.0f32;
            for c in 0..ch {
                let sample_offset = frame_offset + c * 2;
                let s = i16::from_le_bytes([raw_data[sample_offset], raw_data[sample_offset + 1]]);
                sum += s as f32 / 32768.0;
            }
            mono_samples.push(sum / ch as f32);
        }
    } else if audio_format == 3 && bits_per_sample == 32 {
        // 32-bit IEEE float
        let bytes_per_frame = ch * 4;
        let num_frames = raw_data.len() / bytes_per_frame;
        mono_samples.reserve(num_frames);

        for f in 0..num_frames {
            let frame_offset = f * bytes_per_frame;
            let mut sum = 0.0f32;
            for c in 0..ch {
                let sample_offset = frame_offset + c * 4;
                let s = f32::from_le_bytes([
                    raw_data[sample_offset],
                    raw_data[sample_offset + 1],
                    raw_data[sample_offset + 2],
                    raw_data[sample_offset + 3],
                ]);
                sum += s;
            }
            mono_samples.push(sum / ch as f32);
        }
    } else {
        return Err(format!(
            "Unsupported WAV format: format={}, bits={}",
            audio_format, bits_per_sample
        ));
    }

    // Resample to 16,000 Hz if necessary
    if sample_rate != 16000 && !mono_samples.is_empty() {
        return Ok(resample(&mono_samples, sample_rate, 16000));
    }

    Ok(mono_samples)
}

/// Rates a real recording can have. Others would make resampling divide by zero or
/// allocate far more than was uploaded.
const SAMPLE_RATES: std::ops::RangeInclusive<u32> = 4_000..=384_000;

/// Zero crossings of the sinc kernel on each side.
const SINC_WIDTH: f64 = 16.0;

/// Band-limited resampling with a Hann-windowed sinc. Frequencies the new rate cannot carry are
/// removed; plain interpolation would fold them back into the speech band.
fn resample(samples: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    use std::f64::consts::PI;
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    let cutoff = (1.0 / ratio).min(1.0);
    let reach = SINC_WIDTH / cutoff;
    let length = (samples.len() as f64 / ratio).round() as usize;
    (0..length)
        .map(|index| {
            let center = index as f64 * ratio;
            let first = (center - reach).ceil().max(0.0) as usize;
            let last = ((center + reach).floor() as usize).min(samples.len() - 1);
            let (mut sum, mut total) = (0.0, 0.0);
            for (at, &sample) in samples.iter().enumerate().take(last + 1).skip(first) {
                let x = (at as f64 - center) * cutoff;
                let sinc = if x == 0.0 {
                    1.0
                } else {
                    (PI * x).sin() / (PI * x)
                };
                let weight = sinc * (0.5 + 0.5 * (PI * x / SINC_WIDTH).cos());
                sum += weight * f64::from(sample);
                total += weight;
            }
            (sum / total) as f32
        })
        .collect()
}

/// Shifts and scales a waveform to zero mean and unit variance.
pub fn standardize(samples: &mut [f32]) {
    let count = samples.len().max(1) as f64;
    let mean = samples.iter().map(|&x| f64::from(x)).sum::<f64>() / count;
    let square = |x: &f32| (f64::from(*x) - mean).powi(2);
    let deviation = (samples.iter().map(square).sum::<f64>() / count + 1e-7).sqrt();
    for sample in samples {
        *sample = ((f64::from(*sample) - mean) / deviation) as f32;
    }
}

pub const MEL_BINS: usize = 80;
const FRAME_LEN: usize = 400; // 25 ms at 16 kHz
const FRAME_STEP: usize = 160; // 10 ms
const FFT_LEN: usize = 512;
const PRE_EMPHASIS: f32 = 0.97;

/// 80-channel log-mel features as Kaldi computes them (Hamming window, no dither, frames only
/// where they fit), which is what SenseVoice, Paraformer and WeSpeaker models are trained on.
/// `scale` brings samples in `-1..=1` to the range used in training. Returns the features and
/// the number of frames.
pub fn kaldi_fbank(samples: &[f32], scale: f32) -> (Vec<f32>, usize) {
    if samples.len() < FRAME_LEN {
        return (Vec::new(), 0);
    }
    let frames = (samples.len() - FRAME_LEN) / FRAME_STEP + 1;
    let window: Vec<f32> = (0..FRAME_LEN)
        .map(|n| 0.54 - 0.46 * (2.0 * PI * n as f32 / (FRAME_LEN - 1) as f32).cos())
        .collect();
    let filters = mel_filters();
    let mut features = Vec::with_capacity(frames * MEL_BINS);
    let mut buffer = vec![0.0f32; FFT_LEN];
    let mut power = vec![0.0f32; FFT_LEN / 2 + 1];

    for start in (0..frames).map(|frame| frame * FRAME_STEP) {
        let frame = &samples[start..start + FRAME_LEN];
        let mean = frame.iter().sum::<f32>() / FRAME_LEN as f32;
        let mut previous = (frame[0] - mean) * scale;
        for ((out, sample), weight) in buffer.iter_mut().zip(frame).zip(&window) {
            let sample = (sample - mean) * scale;
            *out = (sample - PRE_EMPHASIS * previous) * weight;
            previous = sample;
        }
        buffer[FRAME_LEN..].fill(0.0);
        compute_power_spectrum(&buffer, &mut power);
        features.extend(filters.iter().map(|filter| {
            let energy: f32 = filter.iter().zip(&power).map(|(w, p)| w * p).sum();
            energy.max(f32::EPSILON).ln()
        }));
    }
    (features, frames)
}

/// Compute power spectrum |X(k)|^2 for real signal using radix-2 Cooley-Tukey FFT.
/// Input length MUST be a power of 2 (e.g. 512).
fn compute_power_spectrum(signal: &[f32], output: &mut [f32]) {
    let n = signal.len();
    let num_bins = output.len();

    // Copy signal into real/imag arrays for in-place FFT
    let mut re = signal.to_vec();
    let mut im = vec![0.0f32; n];

    // In-place radix-2 FFT
    fft_in_place(&mut re, &mut im);

    for k in 0..num_bins {
        output[k] = re[k] * re[k] + im[k] * im[k];
    }
}

/// In-place radix-2 Cooley-Tukey FFT. Input length must be a power of 2.
fn fft_in_place(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Butterfly stages
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let angle = -2.0 * PI / len as f32;
        let wn_re = angle.cos();
        let wn_im = angle.sin();

        let mut start = 0;
        while start < n {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;

            for k in 0..half {
                let even = start + k;
                let odd = start + k + half;

                let t_re = w_re * re[odd] - w_im * im[odd];
                let t_im = w_re * im[odd] + w_im * re[odd];

                re[odd] = re[even] - t_re;
                im[odd] = im[even] - t_im;
                re[even] += t_re;
                im[even] += t_im;

                let new_w_re = w_re * wn_re - w_im * wn_im;
                let new_w_im = w_re * wn_im + w_im * wn_re;
                w_re = new_w_re;
                w_im = new_w_im;
            }

            start += len;
        }
        len <<= 1;
    }
}

/// Triangles that are linear on the mel scale, from 20 Hz to 8 kHz. One row of FFT-bin weights
/// per channel.
fn mel_filters() -> Vec<Vec<f32>> {
    let mel = |hz: f32| 1127.0 * (1.0 + hz / 700.0).ln();
    let (low, high) = (mel(20.0), mel(8000.0));
    let step = (high - low) / (MEL_BINS + 1) as f32;
    (0..MEL_BINS)
        .map(|channel| {
            let left = low + channel as f32 * step;
            (0..FFT_LEN / 2)
                .map(|bin| {
                    let at = (mel(bin as f32 * 16000.0 / FFT_LEN as f32) - left) / step;
                    at.min(2.0 - at).max(0.0)
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_synthetic_wav_bytes(num_samples: usize, sample_rate: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        let subchunk2_size = (num_samples * 2) as u32;
        let chunk_size = 36 + subchunk2_size;

        // RIFF header
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&chunk_size.to_le_bytes());
        bytes.extend_from_slice(b"WAVE");

        // "fmt " subchunk
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes()); // subchunk1 size
        bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM format
        bytes.extend_from_slice(&1u16.to_le_bytes()); // 1 channel (mono)
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        let byte_rate = sample_rate * 2;
        bytes.extend_from_slice(&byte_rate.to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes()); // block align
        bytes.extend_from_slice(&16u16.to_le_bytes()); // bits per sample

        // "data" subchunk
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&subchunk2_size.to_le_bytes());

        for i in 0..num_samples {
            let val = ((i as f32 * 0.1).sin() * 10000.0) as i16;
            bytes.extend_from_slice(&val.to_le_bytes());
        }

        bytes
    }

    #[test]
    fn test_parse_wav_mono() {
        let wav_bytes = create_synthetic_wav_bytes(1600, 16000);
        let pcm = decode_audio_to_pcm(&wav_bytes).expect("Failed to parse WAV");
        assert_eq!(pcm.len(), 1600);
        assert!(pcm[0].abs() < 1.0);
    }

    #[test]
    fn impossible_sample_rates_are_rejected() {
        for rate in [0, 1, 1_000_000] {
            assert!(decode_audio_to_pcm(&create_synthetic_wav_bytes(1600, rate)).is_err());
        }
    }

    #[test]
    fn resampling_keeps_speech_and_removes_what_would_alias() {
        let tone = |hz: f32, rate: u32| -> Vec<f32> {
            let step = 2.0 * PI * hz / rate as f32;
            (0..rate / 4).map(|i| (i as f32 * step).sin()).collect()
        };
        let peak = |samples: &[f32]| {
            let middle = &samples[200..samples.len() - 200];
            middle.iter().fold(0.0f32, |peak, x| peak.max(x.abs()))
        };
        let (kept, expected) = (
            resample(&tone(1000.0, 24_000), 24_000, 16_000),
            tone(1000.0, 16_000),
        );
        assert_eq!(kept.len(), expected.len());
        let error: Vec<f32> = kept.iter().zip(&expected).map(|(a, b)| a - b).collect();
        assert!(peak(&error) < 0.01, "{}", peak(&error));
        // 11 kHz does not fit into 16 kHz audio; interpolation would turn it into 5 kHz.
        assert!(peak(&resample(&tone(11_000.0, 24_000), 24_000, 16_000)) < 0.01);
        let raised = resample(&tone(1000.0, 8_000), 8_000, 16_000);
        assert!((peak(&raised) - 1.0).abs() < 0.02);
        assert!(resample(&[], 8_000, 16_000).is_empty());
    }

    #[test]
    fn standardizing_survives_silence_and_nothing() {
        let mut samples = [1.0, 3.0];
        standardize(&mut samples);
        assert!((samples[0] + 1.0).abs() < 1e-3 && (samples[1] - 1.0).abs() < 1e-3);
        let mut silence = [0.5; 4];
        standardize(&mut silence);
        assert_eq!(silence, [0.0; 4]);
        standardize(&mut []);
    }

    /// Reference values from `kaldi-native-fbank` 1.x with dither off and a Hamming window.
    #[test]
    fn features_match_kaldi() {
        let samples: Vec<f32> = (0..800)
            .map(|i| i as f64)
            .map(|i| ((i * 0.05).sin() * 0.5 + (i * i * 0.0004).sin() * 0.2 + 0.1) as f32)
            .collect();
        let (features, frames) = kaldi_fbank(&samples, 32768.0);
        assert_eq!((frames, features.len()), (3, 3 * MEL_BINS));
        let channels = [0, 1, 5, 20, 40, 60, 79];
        for (frame, expected) in [
            (0, [16.542, 17.609, 21.845, 20.536, 12.324, 11.428, 11.286]),
            (2, [16.308, 17.793, 21.744, 17.656, 14.84, 12.292, 11.942]),
        ] {
            for (channel, expected) in channels.into_iter().zip(expected) {
                let got = features[frame * MEL_BINS + channel];
                assert!(
                    (got - expected).abs() < 0.01,
                    "{frame}/{channel}: {got} != {expected}"
                );
            }
        }
    }
}
