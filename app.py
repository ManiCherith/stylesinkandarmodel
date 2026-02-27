from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import numpy as np
import os
import cv2
from PIL import Image
import io
import base64
from groq import Groq
from dotenv import load_dotenv
import uuid

load_dotenv()

app = Flask(__name__)
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def detect_skin_tone(image_path):
    """Detect skin tone from uploaded image"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            return "Medium", (180, 140, 100), "Unable to detect image"
        
        # Convert to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Load face detector
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) > 0:
            x, y, w, h = faces[0]
            face_region = img_rgb[y:y+h, x:x+w]
            avg_color = np.mean(face_region.reshape(-1, 3), axis=0)
        else:
            # Use center of image if no face detected
            h, w = img_rgb.shape[:2]
            center = img_rgb[h//4:3*h//4, w//4:3*w//4]
            avg_color = np.mean(center.reshape(-1, 3), axis=0)
        
        r, g, b = avg_color
        brightness = (r + g + b) / 3
        
        # Classify skin tone
        if brightness > 200:
            tone = "Fair"
        elif brightness > 160:
            tone = "Medium"
        elif brightness > 120:
            tone = "Olive"
        else:
            tone = "Deep"
        
        return tone, (int(r), int(g), int(b)), f"RGB({int(r)}, {int(g)}, {int(b)})"
    
    except Exception as e:
        return "Medium", (180, 140, 100), f"Error: {str(e)}"

def get_styling_recommendations(skin_tone, gender):
    """Get AI styling recommendations from Groq"""
    prompt = f"""You are a professional fashion stylist. Provide detailed styling recommendations for a {gender} with a {skin_tone} skin tone.

    Respond EXACTLY in this format:

    DRESS_CODE
    → Formal
    → Business  
    → Casual
    → Party

    SUGGESTED_OUTFIT
    → [Describe a complete outfit suitable for {skin_tone} skin tone]

    SHIRT_DETAILS
    → Color: [specific color that complements {skin_tone} skin]
    → Type: [shirt type]
    → Brand: [brand suggestion]
    → Fabric: [fabric type]

    PANT_DETAILS
    → Color: [specific color]
    → Type: [pant type]
    → Brand: [brand suggestion]
    → Fabric: [fabric type]

    SHOES_DETAILS
    → Color: [color]
    → Type: [shoe type]
    → Brand: [brand]

    HAIRSTYLE
    → Style: [hairstyle name]
    → How-to: [brief description and maintenance tips]

    ACCESSORIES
    → 1. [accessory]
    → 2. [accessory]
    → 3. [accessory]
    → 4. [accessory]

    COLOR_PALETTE
    → Primary: [color]
    → Secondary: [color]
    → Accent: [color]

    WHY_IT_WORKS
    → [Explain why these recommendations work for {skin_tone} skin tone in 2-3 sentences]
    """
    
    chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model="llama-3.3-70b-versatile",
        max_tokens=1200,
        temperature=0.7
    )
    
    return chat_completion.choices[0].message.content

def get_product_links(skin_tone, gender):
    """Get curated product recommendations"""
    products = {
        "Fair": {
            "Male": [
                {"name": "Light Blue Oxford Shirt", "link": "https://www.amazon.in/s?k=light+blue+oxford+shirt+men", "category": "Shirt"},
                {"name": "Navy Chino Pants", "link": "https://www.myntra.com/chinos?rawQuery=navy+chinos+men", "category": "Pants"},
                {"name": "White Sneakers", "link": "https://www.amazon.in/s?k=white+sneakers+men", "category": "Shoes"},
                {"name": "Silver Watch", "link": "https://www.amazon.in/s?k=silver+watch+men", "category": "Accessory"},
                {"name": "Beige Blazer", "link": "https://www.myntra.com/blazers?rawQuery=beige+blazer+men", "category": "Jacket"},
            ],
            "Female": [
                {"name": "Pastel Pink Dress", "link": "https://www.myntra.com/dresses?rawQuery=pastel+pink+dress", "category": "Dress"},
                {"name": "White Palazzo Pants", "link": "https://www.amazon.in/s?k=white+palazzo+pants+women", "category": "Pants"},
                {"name": "Rose Gold Heels", "link": "https://www.myntra.com/heels?rawQuery=rose+gold+heels", "category": "Shoes"},
                {"name": "Pearl Earrings", "link": "https://www.amazon.in/s?k=pearl+earrings+women", "category": "Accessory"},
                {"name": "Cream Cardigan", "link": "https://www.myntra.com/cardigans?rawQuery=cream+cardigan+women", "category": "Jacket"},
            ]
        },
        "Medium": {
            "Male": [
                {"name": "Coral Linen Shirt", "link": "https://www.amazon.in/s?k=coral+linen+shirt+men", "category": "Shirt"},
                {"name": "Khaki Trousers", "link": "https://www.myntra.com/trousers?rawQuery=khaki+trousers+men", "category": "Pants"},
                {"name": "Brown Leather Shoes", "link": "https://www.amazon.in/s?k=brown+leather+shoes+men", "category": "Shoes"},
                {"name": "Gold Watch", "link": "https://www.amazon.in/s?k=gold+watch+men", "category": "Accessory"},
                {"name": "Olive Jacket", "link": "https://www.myntra.com/jackets?rawQuery=olive+jacket+men", "category": "Jacket"},
            ],
            "Female": [
                {"name": "Terracotta Wrap Dress", "link": "https://www.myntra.com/dresses?rawQuery=terracotta+dress+women", "category": "Dress"},
                {"name": "Mustard Kurta", "link": "https://www.amazon.in/s?k=mustard+kurta+women", "category": "Top"},
                {"name": "Tan Wedges", "link": "https://www.myntra.com/wedges?rawQuery=tan+wedges+women", "category": "Shoes"},
                {"name": "Gold Jhumkas", "link": "https://www.amazon.in/s?k=gold+jhumka+earrings", "category": "Accessory"},
                {"name": "Brown Tote Bag", "link": "https://www.myntra.com/handbags?rawQuery=brown+tote+bag", "category": "Bag"},
            ]
        },
        "Olive": {
            "Male": [
                {"name": "Burgundy Polo Shirt", "link": "https://www.amazon.in/s?k=burgundy+polo+shirt+men", "category": "Shirt"},
                {"name": "Dark Olive Chinos", "link": "https://www.myntra.com/chinos?rawQuery=dark+olive+chinos", "category": "Pants"},
                {"name": "Dark Brown Boots", "link": "https://www.amazon.in/s?k=dark+brown+boots+men", "category": "Shoes"},
                {"name": "Leather Bracelet", "link": "https://www.amazon.in/s?k=leather+bracelet+men", "category": "Accessory"},
                {"name": "Forest Green Jacket", "link": "https://www.myntra.com/jackets?rawQuery=forest+green+jacket+men", "category": "Jacket"},
            ],
            "Female": [
                {"name": "Emerald Green Saree", "link": "https://www.amazon.in/s?k=emerald+green+saree", "category": "Ethnic"},
                {"name": "Deep Orange Anarkali", "link": "https://www.myntra.com/anarkali?rawQuery=deep+orange+anarkali", "category": "Ethnic"},
                {"name": "Copper Heels", "link": "https://www.myntra.com/heels?rawQuery=copper+heels+women", "category": "Shoes"},
                {"name": "Oxidized Silver Jewelry", "link": "https://www.amazon.in/s?k=oxidized+silver+jewelry+set", "category": "Accessory"},
                {"name": "Teal Palazzo", "link": "https://www.amazon.in/s?k=teal+palazzo+pants+women", "category": "Pants"},
            ]
        },
        "Deep": {
            "Male": [
                {"name": "Royal Blue Suit Shirt", "link": "https://www.amazon.in/s?k=royal+blue+formal+shirt+men", "category": "Shirt"},
                {"name": "Deep Purple Formal Pants", "link": "https://www.myntra.com/trousers?rawQuery=deep+purple+formal+trousers", "category": "Pants"},
                {"name": "Black Chelsea Boots", "link": "https://www.amazon.in/s?k=black+chelsea+boots+men", "category": "Shoes"},
                {"name": "Emerald Green Shirt", "link": "https://www.myntra.com/shirts?rawQuery=emerald+green+shirt+men", "category": "Shirt"},
                {"name": "Burgundy Loafers", "link": "https://www.amazon.in/s?k=burgundy+loafers+men", "category": "Shoes"},
            ],
            "Female": [
                {"name": "Bold Red Gown", "link": "https://www.myntra.com/gowns?rawQuery=red+gown+women", "category": "Dress"},
                {"name": "Electric Blue Lehenga", "link": "https://www.amazon.in/s?k=electric+blue+lehenga", "category": "Ethnic"},
                {"name": "Gold Stilettos", "link": "https://www.myntra.com/heels?rawQuery=gold+stilettos+women", "category": "Shoes"},
                {"name": "Statement Gold Necklace", "link": "https://www.amazon.in/s?k=statement+gold+necklace+women", "category": "Accessory"},
                {"name": "Fuchsia Blazer", "link": "https://www.myntra.com/blazers?rawQuery=fuchsia+blazer+women", "category": "Jacket"},
            ]
        }
    }
    
    return products.get(skin_tone, products["Medium"]).get(gender, products["Medium"]["Male"])

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        gender = request.form.get('gender', 'Male')
        
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'success': False, 'error': 'File type not allowed'}), 400
        
        # Save file
        filename = f"{uuid.uuid4()}.jpg"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)
        file.save(filepath)
        
        # Detect skin tone
        skin_tone, rgb, rgb_str = detect_skin_tone(filepath)
        
        # Get AI recommendations
        recommendations = get_styling_recommendations(skin_tone, gender)
        
        # Get product links
        products = get_product_links(skin_tone, gender)
        
        # Clean up uploaded file
        os.remove(filepath)
        
        return jsonify({
            'success': True,
            'skin_tone': skin_tone,
            'rgb': rgb,
            'rgb_str': rgb_str,
            'recommendations': recommendations,
            'products': products,
            'gender': gender
        })
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/health')
def health():
    return jsonify({'status': 'running', 'api': 'connected'})

if __name__ == '__main__':
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static/uploads', exist_ok=True)
    print("🚀 StyleAI Server Starting...")
    print("🌐 Open: http://127.0.0.1:5000")
    app.run(debug=True, host='127.0.0.1', port=5000)