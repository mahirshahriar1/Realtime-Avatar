// audio-processor.js (Corrected Version)

class AudioProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.bufferSize = 4096;
    // We create the buffer once and reuse it
    this.buffer = new Float32Array(this.bufferSize);
    this.bufferIndex = 0;
  }

  process(inputs, outputs, parameters) {
    const inputChannel = inputs[0][0];

    if (inputChannel) {
      // Append new data to our buffer
      this.buffer.set(inputChannel, this.bufferIndex);
      this.bufferIndex += inputChannel.length;

      // When the buffer is full, transfer it to the main thread
      if (this.bufferIndex >= this.bufferSize) {
        // --- THIS IS THE KEY CHANGE ---
        // We transfer the ownership of the buffer's underlying ArrayBuffer.
        // This is a zero-copy operation and is highly efficient.
        // The worklet can no longer use this.buffer.buffer until it's sent back.
        this.port.postMessage(this.buffer, [this.buffer.buffer]);

        // We must now create a new buffer for the next round of audio,
        // as the old one has been transferred away.
        this.buffer = new Float32Array(this.bufferSize);
        this.bufferIndex = 0;
      }
    }
    return true;
  }
}

registerProcessor('audio-processor', AudioProcessor);