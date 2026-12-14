import argparse, subprocess, sys
from classification.svm_train import train_pipeline
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['train','dashboard','api'],default='dashboard'); a=p.parse_args()
    if a.mode=='train':
        art=train_pipeline(); print('Training completed:', art['metrics'])
    elif a.mode=='api':
        subprocess.run([sys.executable,'-m','uvicorn','api.fastapi_app:app','--reload'])
    else:
        subprocess.run([sys.executable,'-m','streamlit','run','dashboard/streamlit_app.py'])
