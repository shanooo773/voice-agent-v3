from fastrtc import Stream,ReplyOnPause
            

def dummy_handler(audio, state):
    # Echo audio unchanged
    return audio, state

stream = Stream(
    ReplyOnPause(
        lambda audio, state: dummy_handler(audio, state)
    ),
    modality="audio"  # Ensure modality is set for audio
)

if __name__ == "__main__":
    # Launch the FastRTC server without specifying `host` or `port`
    stream.ui.launch()