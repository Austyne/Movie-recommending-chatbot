from flask import Flask, render_template, request, jsonify
import json
import os
from datetime import datetime
from finalGroq import response
import speech_recognition as sr
from werkzeug.utils import secure_filename
from flask_cors import CORS
from pydub import AudioSegment
import tempfile
#pip install pydub

# pip install flask python-dotenv SpeechRecognition pydub flask-cors
app = Flask(__name__)
CORS(app)

app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Chat history storage
CHAT_HISTORY_FILE = 'chat_history.json'

def load_chat_history():
    if not os.path.exists(CHAT_HISTORY_FILE):
        return []
    
    try:
        with open(CHAT_HISTORY_FILE, 'r') as f:
            content = f.read().strip()
            if not content:
                return []
            return json.loads(content)
    except (json.JSONDecodeError, IOError) as e:
        print(f"Error loading chat history: {str(e)}")
        return []

def save_chat_history(history):
    try:
        with open(CHAT_HISTORY_FILE, 'w') as f:
            json.dump(history, f, indent=4)
    except IOError as e:
        print(f"Error saving chat history: {str(e)}")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.json['message']
    
    bot_response = response(user_message)
    
    history = load_chat_history()
    history.append({
        'sender': 'user',
        'message': user_message,
        'time': datetime.now().strftime("%H:%M")
    })
    history.append({
        'sender': 'bot',
        'message': bot_response,
        'time': datetime.now().strftime("%H:%M")
    })
    save_chat_history(history)
    
    return jsonify({
        'response': bot_response,
        'history': history
    })

@app.route('/history', methods=['GET'])
def get_history():
    return jsonify(load_chat_history())

@app.route('/process_voice', methods=['POST'])
def process_voice():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file uploaded'}), 400

    audio_file = request.files['audio']

    if audio_file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as temp_webm:
            audio_file.save(temp_webm.name)
            temp_webm_path = temp_webm.name

        wav_path = temp_webm_path.replace(".webm", ".wav")
        AudioSegment.from_file(temp_webm_path, format="webm").export(wav_path, format="wav")

        recognizer = sr.Recognizer()
        with sr.AudioFile(wav_path) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data, language="en-US")

        os.remove(temp_webm_path)
        os.remove(wav_path)

        return jsonify({'text': text})

    except sr.UnknownValueError:
        return jsonify({'error': 'Speech recognision error'}), 400
    except sr.RequestError as e:
        return jsonify({'error': f'Speech recognition service error: {str(e)}'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
        with open(CHAT_HISTORY_FILE, 'w') as f:
            json.dump([], f)
    
        app.run(debug=True, port=5000)
