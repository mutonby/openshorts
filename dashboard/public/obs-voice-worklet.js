/* global AudioWorkletProcessor, sampleRate, registerProcessor */
class OpenShortsVoiceCapture extends AudioWorkletProcessor {
    constructor() {
        super();
        this.ratio = sampleRate / 16000;
        this.remaining = this.ratio;
        this.sum = 0;
        this.index = 0;
        this.packet = new DataView(new ArrayBuffer(3200));
    }

    process(inputs) {
        const channel = inputs[0]?.[0];
        if (!channel) return true;
        for (const sample of channel) {
            // Average the input over one output sample, carrying fractional
            // samples across worklet callbacks at rates such as 44.1 kHz.
            let weight = 1;
            while (weight >= this.remaining) {
                this.sum += sample * this.remaining;
                const average = Math.max(-1, Math.min(1, this.sum / this.ratio));
                this.packet.setInt16(this.index * 2, Math.round(average * 32767), true);
                this.index += 1;
                if (this.index === 1600) {
                    this.port.postMessage(this.packet.buffer, [this.packet.buffer]);
                    this.packet = new DataView(new ArrayBuffer(3200));
                    this.index = 0;
                }
                weight -= this.remaining;
                this.remaining = this.ratio;
                this.sum = 0;
            }
            this.sum += sample * weight;
            this.remaining -= weight;
        }
        return true;
    }
}

registerProcessor('openshorts-voice-capture', OpenShortsVoiceCapture);
