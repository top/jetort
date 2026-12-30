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
        return Ok(resample_linear(&mono_samples, sample_rate, 16000));
    }

    Ok(mono_samples)
}

/// Rates a real recording can have. Others would make resampling divide by zero or
/// allocate far more than was uploaded.
const SAMPLE_RATES: std::ops::RangeInclusive<u32> = 4_000..=384_000;

/// Simple, high-speed linear resampler
fn resample_linear(samples: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if samples.is_empty() || src_rate == dst_rate {
        return samples.to_vec();
    }

    let ratio = src_rate as f64 / dst_rate as f64;
    let dst_len = (samples.len() as f64 / ratio).round() as usize;
    let mut resampled = Vec::with_capacity(dst_len);

    for i in 0..dst_len {
        let src_idx = i as f64 * ratio;
        let base = src_idx.floor() as usize;
        let frac = (src_idx - base as f64) as f32;

        if base + 1 < samples.len() {
            let s0 = samples[base];
            let s1 = samples[base + 1];
            resampled.push(s0 + frac * (s1 - s0));
        } else if base < samples.len() {
            resampled.push(samples[base]);
        } else {
            break;
        }
    }

    resampled
}

/// Standard 80-channel Log-Mel Filterbank (Fbank) feature extractor for ASR models (e.g. SenseVoice)
/// Parameters: 16kHz, 25ms window (400 samples), 10ms frame shift (160 samples), 512 FFT, 80 Mel filters.
pub fn compute_fbank_80(samples: &[f32]) -> (Vec<f32>, usize) {
    let sample_rate = 16000.0f32;
    let frame_len = 400; // 25ms
    let frame_step = 160; // 10ms
    let n_fft = 512;
    let n_mels = 80;

    if samples.len() < frame_len {
        return (Vec::new(), 0);
    }

    let num_frames = (samples.len() - frame_len) / frame_step + 1;
    let mut fbank_features = Vec::with_capacity(num_frames * n_mels);

    // Precompute Hamming window
    let mut window = Vec::with_capacity(frame_len);
    for n in 0..frame_len {
        let w = 0.54 - 0.46 * ((2.0 * PI * n as f32) / (frame_len as f32 - 1.0)).cos();
        window.push(w);
    }

    // Precompute Mel filterbank matrix (80 x (n_fft / 2 + 1))
    let num_bins = n_fft / 2 + 1;
    let mel_filters = create_mel_filters(n_mels, num_bins, sample_rate);

    let mut frame_buf = vec![0.0f32; n_fft];
    let mut power_spectrum = vec![0.0f32; num_bins];

    for f in 0..num_frames {
        let start = f * frame_step;

        // Apply pre-emphasis and window
        for i in 0..frame_len {
            let sample = samples[start + i];
            frame_buf[i] = sample * window[i];
        }
        for i in frame_len..n_fft {
            frame_buf[i] = 0.0;
        }

        // Discrete Fourier Transform (real power spectrum)
        compute_power_spectrum(&frame_buf, &mut power_spectrum);

        // Apply 80 Mel filters
        for m in 0..n_mels {
            let filter = &mel_filters[m];
            let mut mel_energy = 0.0f32;
            for k in 0..num_bins {
                mel_energy += power_spectrum[k] * filter[k];
            }
            // Log-energy with floor to prevent negative infinity
            fbank_features.push((mel_energy.max(1e-5)).ln());
        }
    }

    (fbank_features, num_frames)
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

    // Compute power spectrum |X(k)|^2 / N
    let inv_n = 1.0 / n as f32;
    for k in 0..num_bins {
        output[k] = (re[k] * re[k] + im[k] * im[k]) * inv_n;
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

/// Create triangular Mel filterbank matrix
fn create_mel_filters(n_mels: usize, num_bins: usize, sample_rate: f32) -> Vec<Vec<f32>> {
    let low_freq = 0.0f32;
    let high_freq = sample_rate / 2.0;

    let hz_to_mel = |hz: f32| 2595.0 * (1.0 + hz / 700.0).log10();
    let mel_to_hz = |mel: f32| 700.0 * (10.0f32.powf(mel / 2595.0) - 1.0);

    let low_mel = hz_to_mel(low_freq);
    let high_mel = hz_to_mel(high_freq);

    let mel_step = (high_mel - low_mel) / (n_mels + 1) as f32;
    let mut mel_points = Vec::with_capacity(n_mels + 2);
    for i in 0..=(n_mels + 1) {
        mel_points.push(low_mel + i as f32 * mel_step);
    }

    let mut bin_freqs = Vec::with_capacity(n_mels + 2);
    for mel in &mel_points {
        let hz = mel_to_hz(*mel);
        let bin = ((num_bins as f32 - 1.0) * hz / (sample_rate / 2.0)).round() as usize;
        bin_freqs.push(bin.min(num_bins - 1));
    }

    let mut filters = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        let mut filter = vec![0.0f32; num_bins];
        let left = bin_freqs[m];
        let center = bin_freqs[m + 1];
        let right = bin_freqs[m + 2];

        if center > left {
            for k in left..center {
                filter[k] = (k - left) as f32 / (center - left) as f32;
            }
        }
        if right > center {
            for k in center..=right {
                filter[k] = (right - k) as f32 / (right - center) as f32;
            }
        }
        filters.push(filter);
    }

    filters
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
    fn test_fbank_80_computation() {
        // 800 samples = 50ms at 16kHz
        let samples: Vec<f32> = (0..800).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let (fbank, num_frames) = compute_fbank_80(&samples);
        assert!(num_frames > 0);
        assert_eq!(fbank.len(), num_frames * 80);
    }
}
