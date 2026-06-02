from flask import Flask, request, jsonify
import pipeline
from vae_class import VAE224, ConvEncoder, ConvDecoder, MHSelfAttention, ResUp
import torch
import base64
from io import BytesIO
import traceback

app = Flask(__name__)
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
#torch.serialization.add_safe_globals([VAE224])
vae_model = torch.load("vae_model.pt", map_location=device, weights_only=False)
vae_model.eval()
@app.route("/generate", methods=["POST"])
def generate():
    data = request.json
    text = data.get("text")
    if not text:
        return jsonify({"error": "No text provided"}), 400

    try:
        paths =pipeline.generate_and_upscale(vae_model, text)
        # Convert images to base64
        images_b64 = {}
        for key, path in paths.items():
            with open(path, "rb") as f:
                images_b64[key] = base64.b64encode(f.read()).decode("utf-8")

        return jsonify({
            "message": "Generation complete!",
            "images": images_b64
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
@app.route('/clear_history', methods=['POST'])
def clear_history():
    pipeline.clear_history()
    return jsonify({"status": "success", "message": "Conversation history cleared."})
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False, use_reloader=False)
