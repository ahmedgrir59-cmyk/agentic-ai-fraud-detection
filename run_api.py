"""Start the local demonstration API."""
import uvicorn
if __name__ == '__main__':
    uvicorn.run('api.fastapi_app:app', host='127.0.0.1', port=8000)
