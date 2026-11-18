from supertonic import TTS


def main():
    tts = TTS(auto_download=True)
    style = tts.get_voice_style(voice_name="M1")
    wav, duration = tts.synthesize(
        "A gentle breeze moved through the open window.",
        voice_style=style,
        lang="en",
    )
    tts.save_audio(wav, "output.wav")


if __name__ == "__main__":
    main()
