class PCM16Processor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._targetSampleRate = 16000;
    this._chunkSize = 2048; // 128ms at 16kHz
    this._buffer = new Float32Array(this._chunkSize);
    this._bufferIndex = 0;
    this._resamplePos = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || input[0].length === 0) {
      return true;
    }

    const channelData = input[0];
    const ratio = sampleRate / this._targetSampleRate;

    // Compute RMS for UI VU meter
    let sumSq = 0;
    for (let i = 0; i < channelData.length; i++) {
      sumSq += channelData[i] * channelData[i];
    }
    const rms = Math.sqrt(sumSq / channelData.length);

    if (Math.abs(ratio - 1.0) < 1e-4) {
      for (let i = 0; i < channelData.length; i++) {
        this._pushSample(channelData[i], rms);
      }
    } else {
      // Linear interpolation downsampling to 16kHz
      while (this._resamplePos < channelData.length) {
        const idx = Math.floor(this._resamplePos);
        const frac = this._resamplePos - idx;
        const s0 = channelData[idx];
        const s1 = idx + 1 < channelData.length ? channelData[idx + 1] : s0;
        const sample = s0 + (s1 - s0) * frac;
        this._pushSample(sample, rms);
        this._resamplePos += ratio;
      }
      this._resamplePos -= channelData.length;
    }

    return true;
  }

  _pushSample(sample, rms) {
    this._buffer[this._bufferIndex++] = sample;
    if (this._bufferIndex >= this._chunkSize) {
      const pcm16 = new Int16Array(this._chunkSize);
      for (let i = 0; i < this._chunkSize; i++) {
        const clamped = Math.max(-1, Math.min(1, this._buffer[i]));
        pcm16[i] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
      }
      this.port.postMessage(
        { pcm: pcm16.buffer, rms },
        [pcm16.buffer]
      );
      this._bufferIndex = 0;
    }
  }
}

registerProcessor("pcm16-processor", PCM16Processor);
