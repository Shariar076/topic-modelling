import os
import glob
import wave
import requests
import contextlib
import pandas as pd
from tqdm import tqdm

def get_duration(fname: str):
    try:
        with contextlib.closing(wave.open(fname,'r')) as f:
            frames = f.getnframes()
            rate = f.getframerate()
            duration = frames / float(rate)
            return duration
    except Exception as ex:
            print(fname, "is Faulty")
            return 0
    

def get_transcript(fname: str):
    url = "http://172.16.4.134:2715/meeting-transcribe/v1"

    payload = {}
    files=[
    ('file1',('file',open(fname,'rb'),'application/octet-stream'))
    ]
    headers = {}
    response = requests.request("POST", url, headers=headers, data=payload, files=files)
    if response.status_code==200:
         return response.json()['result']
    else:
         print(fname, "transcripton failed:", response.text)
         return "api-failure"


file_paths = glob.glob('./2025/**/*.wav', recursive=True)

print("Total files:", len(file_paths))

total_duration=sum([get_duration(file_path) for file_path in file_paths])
print("Total duration:", round(total_duration/3600, 2), " hours")


if os.path.exists("recording_transcripts.csv"):
     df = pd.read_csv("recording_transcripts.csv")
else:
     df = pd.DataFrame(columns=['file_path', 'duration', 'raw_transcript'])

data = []

for file_path in tqdm(file_paths, ascii=True, file=open("run.log", "w")):
    if file_path in df.file_path.unique():
         print(file_path, "Already Exists.")
         continue
    else:
         duration = get_duration(fname=file_path)
         
         if duration >0:
              trancript = get_transcript(fname=file_path)
              if trancript != 'api-failure':
                   data.append({
                        'file_path': file_path,
                        'duration': duration,
                        'raw_transcript': trancript
                   })
                   pd.concat([df, pd.DataFrame(data)]).to_csv("recording_transcripts.csv", index=False)