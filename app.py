import gradio as gr
from diffusers import StableDiffusionPipeline
import torch
import random
from PIL import Image

# 3️⃣ Détection GPU / CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16 if device=="cuda" else torch.float32
).to(device)

# 4️⃣ Styles et mini-préréglages
STYLES = {
    "Cyberpunk": ["futuristic city, neon lights, cyberpunk style, ultra detailed",
                  "cyberpunk hacker, glowing screens, cinematic lighting",
                  "flying cars in a rainy neon street"],
    "Studio Ghibli": ["fantasy landscape, cute characters, anime, soft colors",
                      "flying house over magical forest, pastel colors",
                      "young wizard walking through whimsical village"],
    "Realistic": ["photorealistic portrait, ultra detailed, 4K",
                  "modern luxury kitchen, sunlight, realistic",
                  "mountains at sunrise, hyper-detailed"],
    "Fantasy": ["magical forest, glowing plants, fairies flying, enchanted",
                "majestic dragon over mystical castle at sunset",
                "elven warrior on cliff, fantasy armor, cinematic"],
    "Sci-Fi": ["spaceship flying above alien planet, futuristic, epic",
               "robot city on mars, glowing lights, cinematic",
               "cybernetic soldier in high-tech armor"],
    "Abstract Art": ["colorful abstract patterns, digital art, vibrant",
                     "surreal shapes, flowing colors, dreamlike",
                     "modern art composition, futuristic style"]
}

# 5️⃣ Texte dynamique du robot
ROBOT_TEXT = {
    "Cyberpunk": "⚡ Prépare-toi pour un futur néon incroyable !",
    "Studio Ghibli": "🌸 Un monde doux et magique arrive !",
    "Realistic": "📷 Capturons le réalisme ultime…",
    "Fantasy": "🪄 Abracadabra ! Le fantastique surgit !",
    "Sci-Fi": "🚀 Bienvenue dans l’espace futuriste !",
    "Abstract Art": "🎨 Explosion de couleurs en approche !"
}

# 6️⃣ Historique des images
history_images = []

# 7️⃣ Fonction génération avec fade-in + negative prompts
def generate_image(prompt, style):
    robot_loading = "Loading… ✨"
    style_prompt = random.choice(STYLES[style])
    full_prompt = f"{prompt}, {style_prompt}"
    negative_prompt = "human, person, girl, boy"  # éviter erreurs genre "cute cat" = humain

    image = pipe(prompt=full_prompt, negative_prompt=negative_prompt).images[0]

    # Ajouter à l'historique
    history_images.insert(0, image.copy())
    if len(history_images) > 12:  # max 12 images
        history_images.pop()

    return ROBOT_TEXT[style], image, history_images

# 8️⃣ Interface Gradio stylisée
with gr.Blocks(css="""
body {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: white;
    font-family: 'Arial', sans-serif;
}
#generate-button {
    background: linear-gradient(90deg, #1f8ef1, #2d2dff);
    color: white;
    font-weight: bold;
    border-radius: 25px;
    font-size: 18px;
    padding: 12px 25px;
    margin-top:10px;
    transition: all 0.3s;
}
#generate-button:hover {opacity:0.85; transform: scale(1.05);}
.gr-box {border-radius:15px; padding:15px; background: rgba(255,255,255,0.05);}
#robot-img {border-radius:50%; width:130px; height:130px; animation: float 2s infinite;}
@keyframes float {0% {transform: translateY(0);}50% {transform: translateY(-10px);}100% {transform: translateY(0);}}
#generated-image {transition: all 1s ease-in-out; filter: drop-shadow(0 0 25px #00f);}
.gr-textbox, .gr-dropdown {background: rgba(255,255,255,0.05); color:white; border-radius:15px; font-size:16px;}
#history-gallery .gr-gallery {display:grid; grid-template-columns:repeat(2,1fr); gap:10px; max-height:300px; overflow-y:auto; border-radius:15px;}
""") as demo:

    gr.Markdown("## 🤖 Générateur d’images IA ultra stylisé 🎨")

    with gr.Row():
        robot_output = gr.Textbox(value="Salut ! Choisis un style et écris ton prompt…",
                                  interactive=False, label="Ton assistant", lines=2)
        gr.HTML("""<img id="robot-img" src="https://media1.giphy.com/media/v1.Y2lkPTc5MGI3NjExd3QzZ2JzaTU5eHZwNTl1NXg1dGl4enZtcDdyZzcyM2VuanI3d2VrMiZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/hWhzyAxIu6rVS5AKbP/giphy.gif"/>""")

    with gr.Row():
        prompt_input = gr.Textbox(label="Ton prompt", placeholder="Écris ton prompt ici…", lines=2)
        style_dropdown = gr.Dropdown(label="Choisis un style", choices=list(STYLES.keys()), value="Cyberpunk")
        generate_btn = gr.Button("✨ Générer l’image", elem_id="generate-button")

    output_image = gr.Image(label="Image générée", interactive=False, elem_id="generated-image")

    with gr.Row():
        gallery_btn = gr.Button("🖼 Galerie")
        gallery_output = gr.Gallery(label="Historique", show_label=True, visible=False, elem_id="history-gallery")

    # Généartion
    generate_btn.click(fn=generate_image,
                       inputs=[prompt_input, style_dropdown],
                       outputs=[robot_output, output_image, gallery_output])

    # Bouton galerie pour afficher/masquer
    def toggle_gallery(gallery):
        return gr.update(visible=not gallery.visible)

    gallery_btn.click(toggle_gallery, inputs=gallery_output, outputs=gallery_output)

# 9️⃣ Lancer avec lien partageable
demo.launch(share=True)

