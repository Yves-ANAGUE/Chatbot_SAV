# chatbot_sav.py
import os
import re
import json
import csv
from datetime import datetime
import gradio as gr
from ctransformers import AutoModelForCausalLM  # ✅ remplacement pipeline

# -----------------------
# Configuration modèle
# -----------------------
MODEL_PATH = r"C:\IA_Projects\models\mistral-7b-v0.1.Q4_K_M.gguf"  # ✅ modèle GGUF quantifié
GEN_KWARGS = {
    "max_new_tokens": 120,
    "temperature": 0.25,
    "top_p": 0.9,
    "repetition_penalty": 1.05,
}
SYSTEM_INSTRUCTION = (
    "Vous êtes un assistant de service après-vente francophone, professionnel, poli et concis. "
    "Toujours répondre en français, sans inventer d’informations. "
    "Si vous ne savez pas, demandez des précisions."
)

# -----------------------
# FAQ (réponses fixes entreprise)
# -----------------------
FAQ = {
    "retour": "📌 [Réponse officielle] Nos retours sont possibles sous 30 jours avec produit intact et accessoires inclus.",
    "garantie": "📌 [Réponse officielle] Tous nos produits sont garantis 2 ans pièces et main-d'œuvre.",
    "livraison": "📌 [Réponse officielle] La livraison prend généralement 3 à 5 jours ouvrés.",
    "remboursement": "📌 [Réponse officielle] Les remboursements sont effectués sous 7 jours après validation de votre retour."
}

# -----------------------
# Charger modèle GGUF
# -----------------------
print("⏳ Chargement du modèle Zephyr-7B quantifié (GGUF int4)...")
generator = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    model_type="llama",  # Zephyr basé sur LLaMA/Mistral
    gpu_layers=0  # 0 = CPU uniquement
)
print("✅ Modèle chargé avec succès !")

# -----------------------
# Fichier de stockage
# -----------------------
FICHIER_CONV = "conversations.json"

def charger_conversations():
    if os.path.exists(FICHIER_CONV):
        try:
            with open(FICHIER_CONV, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def sauvegarder_conversations(conversations):
    with open(FICHIER_CONV, "w", encoding="utf-8") as f:
        json.dump(conversations, f, ensure_ascii=False, indent=2)

conversations_store = charger_conversations()

# -----------------------
# Utilitaires conversation
# -----------------------
def make_conv_name_from_text(text):
    t = (text or "").strip()
    if not t:
        return "Conversation " + datetime.now().strftime("%d-%m-%Y %Hh%M")
    words = re.findall(r"\w+", t, flags=re.UNICODE)
    snippet = " ".join(words[:6])
    name = snippet.capitalize() if snippet else "Conversation " + datetime.now().strftime("%d-%m-%Y %Hh%M")
    name = re.sub(r'[\\/*?:"<>|]', "", name)
    return name

def sorted_conv_choices(conversations):
    items = []
    for name, data in (conversations or {}).items():
        ts = data.get("timestamp", "")
        try:
            key = datetime.fromisoformat(ts)
        except Exception:
            key = datetime.min
        items.append((name, key))
    items.sort(key=lambda x: x[1], reverse=True)
    return [n for n, _ in items]

def format_history_for_chatbox(messages):
    pairs = []
    client = None
    for m in messages:
        if m["role"] == "Client":
            client = m["text"]
        elif m["role"] == "Bot":
            if client is None:
                pairs.append(("", m["text"]))
            else:
                pairs.append((client, m["text"]))
                client = None
    return pairs

# -----------------------
# Détection hallucinations
# -----------------------
DATE_OR_NUMBER_PATTERN = re.compile(r"\b(\d{4}|\d{1,3}(?:[.,]\d{3})*(?:[.,]\d+)?|%|\beuro\b|\b€\b)\b", flags=re.IGNORECASE)

def contains_numeric_or_date(text):
    return bool(DATE_OR_NUMBER_PATTERN.search(text))

def context_contains_same_entities(context, reply):
    found_reply = set(re.findall(r"\d{1,4}(?:[./-]\d{1,4})?|\d+(?:[.,]\d+)?", reply))
    found_ctx = set(re.findall(r"\d{1,4}(?:[./-]\d{1,4})?|\d+(?:[.,]\d+)?", context or ""))
    for token in found_reply:
        if token not in found_ctx:
            return False
    return True

def is_potential_hallucination(reply, context):
    if contains_numeric_or_date(reply):
        if not context_contains_same_entities(context, reply):
            return True
    return False

# -----------------------
# Actions principales
# -----------------------
def create_new_conversation_from_hint(hint, convs):
    convs = convs or {}
    name = make_conv_name_from_text(hint)
    if name in convs:
        name = f"{name} ({datetime.now().strftime('%H:%M:%S')})"
    convs[name] = {"timestamp": datetime.now().isoformat(), "messages": []}
    sauvegarder_conversations(convs)
    choices = sorted_conv_choices(convs)
    return gr.update(choices=choices, value=name), convs

def load_conversation(conv_name, convs):
    convs = convs or {}
    if not conv_name:
        return []
    data = convs.get(conv_name, {"messages": []})
    return format_history_for_chatbox(data.get("messages", []))

def reset_conversation(conv_name, convs):
    convs = convs or {}
    if not conv_name:
        return [], gr.update(choices=sorted_conv_choices(convs), value=None), convs
    convs[conv_name] = {"timestamp": datetime.now().isoformat(), "messages": []}
    sauvegarder_conversations(convs)
    return [], gr.update(choices=sorted_conv_choices(convs), value=conv_name), convs

def export_single_json(conv_name, convs):
    data = {conv_name: convs.get(conv_name, {})} if conv_name else {}
    filename = f"conversation_{datetime.now().strftime('%Y%m%d%H%M%S')}.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return filename

def export_single_csv(conv_name, convs):
    filename = f"conversation_{datetime.now().strftime('%Y%m%d%H%M%S')}.csv"
    with open(filename, "w", newline='', encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["role", "text"])
        if conv_name and convs and conv_name in convs:
            for m in convs[conv_name].get("messages", []):
                writer.writerow([m.get("role"), m.get("text")])
    return filename

def export_all(convs):
    filename = f"conversations_{datetime.now().strftime('%Y%m%d%H%M%S')}.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(convs or {}, f, ensure_ascii=False, indent=2)
    return filename

def send_message(user_message, conv_name, convs):
    convs = convs or {}
    user_message = (user_message or "").strip()
    if user_message == "":
        return gr.update(), gr.update(choices=sorted_conv_choices(convs), value=conv_name), convs, "Prêt"

    if not conv_name:
        conv_name = make_conv_name_from_text(user_message)
        if conv_name in convs:
            conv_name = f"{conv_name} ({datetime.now().strftime('%H:%M:%S')})"
        convs[conv_name] = {"timestamp": datetime.now().isoformat(), "messages": []}

    convs[conv_name]["messages"].append({"role": "Client", "text": user_message})
    convs[conv_name]["timestamp"] = datetime.now().isoformat()

    reply = None
    for key, answer in FAQ.items():
        if user_message.lower().strip() == key:  # ✅ match strict
            reply = answer
            break

    status = "Modèle en cours de réponse…"

    if not reply:
        N_MESSAGES_CONTEXT = 4  # ✅ réduire le contexte
        msgs = convs[conv_name]["messages"][-(N_MESSAGES_CONTEXT*2):]
        contexte_parts = [f"System: {SYSTEM_INSTRUCTION}"]
        for m in msgs:
            contexte_parts.append(f"{m['role']}: {m['text']}")
        contexte_parts.append("Bot:")
        prompt = "\n".join(contexte_parts)

        try:
            reply = generator(prompt, **GEN_KWARGS)
            reply = reply.strip() if isinstance(reply, str) else str(reply).strip()
            if not reply:
                reply = "Désolé, je n'ai pas bien saisi. Peux-tu reformuler ?"
            status = "Réponse terminée."
        except Exception as e:
            print("Erreur génération :", e)
            reply = "❌ Une erreur est survenue lors de la génération."
            status = "Erreur : modèle indisponible."

        reply = re.split(r"(Client:|System:)", reply)[0].strip()

        if is_potential_hallucination(reply, "\n".join([m["text"] for m in msgs])):
            reply = "⚠️ (Information à vérifier) " + reply

    convs[conv_name]["messages"].append({"role": "Bot", "text": reply})
    convs[conv_name]["timestamp"] = datetime.now().isoformat()
    sauvegarder_conversations(convs)

    history_pairs = format_history_for_chatbox(convs[conv_name]["messages"])
    choices = sorted_conv_choices(convs)
    return history_pairs, gr.update(choices=choices, value=conv_name), convs, status

# -----------------------
# Interface Gradio
# -----------------------
conversations_initial = conversations_store or {}
choices_initial = sorted_conv_choices(conversations_initial)

with gr.Blocks(css="""
body, .gradio-container { height: 100vh; margin: 0; }
:root { --bg1: #f8fbff; --bg2: #f0f7ff; --accent1: #e9f3ff; }
.main-wrapper { height: 100vh; overflow-y: auto; display:flex; gap:8px; padding:8px;
  background: linear-gradient(135deg, var(--bg1), var(--bg2), var(--accent1));
  background-size: 400% 400%; animation: gradientMove 12s ease infinite; font-family: Inter, Arial; }
@keyframes gradientMove { 0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%} }

.left-col, .right-col { flex-direction:column; gap:6px; font-size:13px; overflow-y:auto; max-height:90vh; }
.left-col { width: 260px; background: rgba(255,255,255,0.9); border-radius:10px; padding:6px; }
.right-col { flex:1; background: rgba(255,255,255,0.95); border-radius:10px; padding:6px; }

.gr-chatbot { height: 65vh !important; overflow:auto; }
.gr-button { border-radius:6px !important; padding:5px 8px !important; font-size:13px !important; }
.gr-textbox textarea { font-size:13px; }
""") as demo:

    gr.HTML("<h2 style='margin:4px'>🤖 Chatbot SAV — Démo</h2>")

    with gr.Row(elem_classes="main-wrapper"):
        with gr.Column(elem_classes="left-col"):
            conv_selector = gr.Dropdown(choices=choices_initial, value=choices_initial[0] if choices_initial else None, label="Conversations", interactive=True)
            new_conv_hint = gr.Textbox(label="Créer nouvelle", placeholder="Nom auto", lines=1)
            bouton_new_conv = gr.Button("➕ Créer")
            bouton_delete = gr.Button("🗑️ Supprimer")

            with gr.Accordion("📂 Exporter", open=False):
                bouton_export_all = gr.Button("⬇️ Tout (.json)")
                bouton_export_selected_json = gr.Button("⬇️ Cette conv (.json)")
                bouton_export_selected_csv = gr.Button("⬇️ Cette conv (.csv)")
                export_file = gr.File(value=None, interactive=False)

        with gr.Column(elem_classes="right-col"):
            chatbox = gr.Chatbot(label="Conversation", elem_classes="gr-chatbot")
            with gr.Row():
                user_input = gr.Textbox(label="Votre message", placeholder="Tapez ici...", lines=2)
                bouton_envoyer = gr.Button("Envoyer ✉️")
            with gr.Row():
                bouton_reset = gr.Button("🔄 Réinitialiser")
                status_info = gr.Textbox(label="Statut", value="Prêt", interactive=False)

    conv_state = gr.State(conversations_initial)

    def on_select_conv(name, convs):
        hist = load_conversation(name, convs or {})
        return hist, gr.update(value=name)
    conv_selector.change(on_select_conv, inputs=[conv_selector, conv_state], outputs=[chatbox, conv_selector])

    bouton_new_conv.click(create_new_conversation_from_hint, inputs=[new_conv_hint, conv_state], outputs=[conv_selector, conv_state])
    bouton_delete.click(lambda name, convs: (gr.update(choices=sorted_conv_choices(convs), value=None), {k:v for k,v in convs.items() if k!=name}), 
                        inputs=[conv_selector, conv_state], outputs=[conv_selector, conv_state])

    bouton_export_all.click(export_all, inputs=[conv_state], outputs=[export_file])
    bouton_export_selected_json.click(export_single_json, inputs=[conv_selector, conv_state], outputs=[export_file])
    bouton_export_selected_csv.click(export_single_csv, inputs=[conv_selector, conv_state], outputs=[export_file])

    bouton_reset.click(reset_conversation, inputs=[conv_selector, conv_state], outputs=[chatbox, conv_selector, conv_state])
    bouton_envoyer.click(send_message, inputs=[user_input, conv_selector, conv_state], outputs=[chatbox, conv_selector, conv_state, status_info])

# -----------------------
# Lancer app
# -----------------------
if __name__ == "__main__":
    demo.launch(pwa=True)

from fastapi.middleware.cors import CORSMiddleware

