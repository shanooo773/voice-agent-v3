import sounddevice as sd

print("Default input device:", sd.default.device)
print("Default samplerate:", sd.query_devices(kind='input').get('default_samplerate', None))

print("\nAll devices:")
print(sd.query_devices())
