# api_chatbot.py
import os
import re
from datetime import datetime, timedelta
from typing import Optional, List

from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, ForeignKey
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

from ctransformers import AutoModelForCausalLM

# -------------------------
# Config PostgreSQL
# -------------------------
DB_URL = "postgresql+psycopg2://postgres:Capuche24@localhost:5432/chatbot_sav"
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

# -------------------------
# Authentification
# -------------------------
SECRET_KEY = "ton_secret_ultra_long_et_complexe"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/login")

# -------------------------
# Modèles SQLAlchemy
# -------------------------
class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, nullable=False)
    first_name = Column(String, nullable=True)
    last_name = Column(String, nullable=True)
    hashed_password = Column(String, nullable=False)
    free_quota = Column(Integer, default=20)  # nombre de messages gratuits
    theme = Column(String, default="light")   # "light" ou "dark"
    model_path = Column(String, default="mistral-7b-v0.1.Q4_K_M.gguf")

    conversations = relationship("Conversation", back_populates="user", cascade="all, delete")

class Conversation(Base):
    __tablename__ = "conversations"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    title = Column(String, default=None)
    created_at = Column(DateTime, default=datetime.utcnow)
    messages = relationship("Message", back_populates="conversation", cascade="all, delete")
    user = relationship("User", back_populates="conversations")

class Message(Base):
    __tablename__ = "messages"
    id = Column(Integer, primary_key=True, index=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id"))
    role = Column(String, nullable=False)  # "Client" ou "Bot"
    text = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)
    conversation = relationship("Conversation", back_populates="messages")

class FAQ(Base):
    __tablename__ = "faq"
    id = Column(Integer, primary_key=True, index=True)
    keyword = Column(String, unique=True, nullable=False)
    answer = Column(Text, nullable=False)

# -------------------------
# Création des tables
# -------------------------
Base.metadata.create_all(bind=engine)

# -------------------------
# FAQ par défaut
# -------------------------
DEFAULT_FAQ = {
    "retour": "📌 Retours possibles sous 30 jours avec produit intact.",
    "garantie": "📌 Garantie 2 ans pièces et main-d'œuvre.",
    "livraison": "📌 Livraison 3 à 5 jours ouvrés.",
    "remboursement": "📌 Remboursement sous 7 jours après validation du retour."
}
with SessionLocal() as db:
    if db.query(FAQ).count() == 0:
        for k, v in DEFAULT_FAQ.items():
            db.add(FAQ(keyword=k, answer=v))
        db.commit()

# -------------------------
# Modèle LLM
# -------------------------
MODEL_DIR = r"C:\IA_Projects\models"
GEN_KWARGS = {"max_new_tokens": 120, "temperature": 0.25, "top_p": 0.9, "repetition_penalty": 1.05}
SYSTEM_PROMPT = "Vous êtes un assistant SAV francophone, poli et concis."

models_cache = {}

def get_model(path: str):
    if path not in models_cache:
        model_file = os.path.join(MODEL_DIR, path)
        if not os.path.exists(model_file):
            raise FileNotFoundError(f"Modèle {path} introuvable")
        models_cache[path] = AutoModelForCausalLM.from_pretrained(model_file, model_type="llama", gpu_layers=0)
    return models_cache[path]

# -------------------------
# JWT utils
# -------------------------
def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    expire = datetime.utcnow() + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

def verify_password(plain, hashed):
    return pwd_context.verify(plain, hashed)

def get_password_hash(password):
    return pwd_context.hash(password)

def get_current_user(token: str = Depends(oauth2_scheme)):
    db = SessionLocal()
    credentials_exception = HTTPException(401, "Non authentifié")
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id: int = int(payload.get("sub"))
        if user_id is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise credentials_exception
    return user

# -------------------------
# FastAPI
# -------------------------
app = FastAPI(title="Chatbot SAV API")

# -------------------------
# Schémas Pydantic
# -------------------------
class UserCreate(BaseModel):
    email: str
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str

class MessageRequest(BaseModel):
    conversation_id: Optional[int] = None
    text: str

class ChatResponse(BaseModel):
    conversation_id: int
    reply: str
    quota_left: int

class FAQRequest(BaseModel):
    keyword: str
    answer: str

class SettingsUpdate(BaseModel):
    theme: Optional[str] = None
    model_path: Optional[str] = None

class UserProfile(BaseModel):
    email: str
    first_name: Optional[str]
    last_name: Optional[str]
    free_quota: int
    theme: str
    model_path: str

# -------------------------
# Config choix utilisateur
# -------------------------
AVAILABLE_MODELS = [
    "mistral-7b-v0.1.Q4_K_M.gguf",
    "mistral-7b-v0.1.Q5_K_M.gguf",
    "zephyr-7b-beta.Q4_K_M.gguf",
]

AVAILABLE_THEMES = ["light", "dark", "solarized", "dracula"]


# -------------------------
# Liste des modèles et thèmes
# -------------------------
@app.get("/models")
def list_models():
    """
    Retourne les modèles disponibles dans le dossier C:\\IA_Projects\\models
    """
    return {"models": AVAILABLE_MODELS}

@app.get("/themes")
def list_themes():
    """
    Retourne les thèmes disponibles
    """
    return {"themes": AVAILABLE_THEMES}



# -------------------------
# Endpoints Auth & Profil
# -------------------------
@app.post("/register")
def register(user: UserCreate):
    db = SessionLocal()
    if db.query(User).filter(User.email == user.email).first():
        raise HTTPException(400, "Email déjà enregistré")
    hashed_pw = get_password_hash(user.password)
    new_user = User(email=user.email, first_name=user.first_name, last_name=user.last_name, hashed_password=hashed_pw)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return {"status": "ok", "user_id": new_user.id}

@app.post("/login", response_model=Token)
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    db = SessionLocal()
    user = db.query(User).filter(User.email == form_data.username).first()
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(400, "Identifiants invalides")
    access_token = create_access_token(data={"sub": str(user.id)})
    return {"access_token": access_token, "token_type": "bearer"}

@app.get("/me", response_model=UserProfile)
def get_me(user: User = Depends(get_current_user)):
    return UserProfile(
        email=user.email,
        first_name=user.first_name,
        last_name=user.last_name,
        free_quota=user.free_quota,
        theme=user.theme,
        model_path=user.model_path
    )

@app.patch("/me")
def update_me(data: SettingsUpdate, user: User = Depends(get_current_user)):
    db = SessionLocal()

    if data.theme:
        if data.theme not in AVAILABLE_THEMES:
            raise HTTPException(400, f"Thème invalide. Choisissez parmi {AVAILABLE_THEMES}")
        user.theme = data.theme

    if data.model_path:
        if data.model_path not in AVAILABLE_MODELS:
            raise HTTPException(400, f"Modèle invalide. Choisissez parmi {AVAILABLE_MODELS}")
        user.model_path = data.model_path

    db.commit()
    return {"status": "ok", "theme": user.theme, "model": user.model_path}



@app.delete("/me")
def delete_me(user: User = Depends(get_current_user)):
    db = SessionLocal()
    db.delete(user)
    db.commit()
    return {"status": "deleted"}



# -------------------------
# Chatbot
# -------------------------
@app.post("/chat", response_model=ChatResponse)
def chat(req: MessageRequest, user: User = Depends(get_current_user)):
    db = SessionLocal()

    if user.free_quota <= 0:
        raise HTTPException(402, "Quota gratuit épuisé")

    if req.conversation_id:
        conv = db.query(Conversation).filter_by(id=req.conversation_id, user_id=user.id).first()
        if not conv:
            raise HTTPException(404, "Conversation introuvable")
    else:
        conv = Conversation(user_id=user.id, title=datetime.utcnow().strftime("%Y-%m-%d %H:%M"))
        db.add(conv)
        db.commit()
        db.refresh(conv)

    msg_client = Message(conversation_id=conv.id, role="Client", text=req.text)
    db.add(msg_client)
    db.commit()

    faq_entry = db.query(FAQ).filter(FAQ.keyword == req.text.lower().strip()).first()
    if faq_entry:
        reply = faq_entry.answer
    else:
        last_msgs = db.query(Message).filter_by(conversation_id=conv.id).order_by(Message.timestamp.desc()).limit(4).all()
        context_parts = [f"System: {SYSTEM_PROMPT}"]
        for m in reversed(last_msgs):
            context_parts.append(f"{m.role}: {m.text}")
        context_parts.append("Bot:")
        prompt = "\n".join(context_parts)

        try:
            model = get_model(user.model_path)
            reply = model(prompt, **GEN_KWARGS).strip()
        except Exception as e:
            print("Erreur modèle:", e)
            reply = "❌ Erreur génération"

        reply = re.split(r"(Client:|System:)", reply)[0].strip()

    msg_bot = Message(conversation_id=conv.id, role="Bot", text=reply)
    db.add(msg_bot)

    user.free_quota -= 1
    db.commit()

    return ChatResponse(conversation_id=conv.id, reply=reply, quota_left=user.free_quota)

# -------------------------
# Conversations CRUD
# -------------------------
@app.get("/conversations")
def list_conversations(user: User = Depends(get_current_user)):
    db = SessionLocal()
    convs = db.query(Conversation).filter_by(user_id=user.id).all()
    return [{"id": c.id, "title": c.title, "created_at": c.created_at} for c in convs]

@app.get("/conversations/{conv_id}")
def get_conversation(conv_id: int, user: User = Depends(get_current_user)):
    db = SessionLocal()
    conv = db.query(Conversation).filter_by(id=conv_id, user_id=user.id).first()
    if not conv:
        raise HTTPException(404, "Conversation introuvable")
    return {
        "id": conv.id,
        "title": conv.title,
        "created_at": conv.created_at,
        "messages": [{"role": m.role, "text": m.text, "time": m.timestamp} for m in conv.messages]
    }

@app.patch("/conversations/{conv_id}")
def rename_conversation(conv_id: int, title: str, user: User = Depends(get_current_user)):
    db = SessionLocal()
    conv = db.query(Conversation).filter_by(id=conv_id, user_id=user.id).first()
    if not conv:
        raise HTTPException(404, "Conversation introuvable")
    conv.title = title
    db.commit()
    return {"status": "ok", "new_title": conv.title}

@app.delete("/conversations/{conv_id}")
def delete_conversation(conv_id: int, user: User = Depends(get_current_user)):
    db = SessionLocal()
    conv = db.query(Conversation).filter_by(id=conv_id, user_id=user.id).first()
    if not conv:
        raise HTTPException(404, "Conversation introuvable")
    db.delete(conv)
    db.commit()
    return {"status": "deleted"}

# -------------------------
# FAQ
# -------------------------
@app.get("/faq")
def get_faq():
    db = SessionLocal()
    return db.query(FAQ).all()

@app.post("/faq")
def add_faq(req: FAQRequest):
    db = SessionLocal()
    faq = FAQ(keyword=req.keyword.lower(), answer=req.answer)
    db.add(faq)
    db.commit()
    return {"status": "ok", "id": faq.id}

from fastapi import status

# -------------------------
# Logout (côté serveur = symbolique, car JWT est stateless)
# -------------------------
@app.post("/logout")
def logout(user: User = Depends(get_current_user)):
    """
    Le frontend doit supprimer le token JWT côté client.
    Ici on renvoie juste une confirmation.
    """
    return {"status": "ok", "message": "Déconnecté avec succès. Supprimez le token côté frontend."}


# -------------------------
# Suppression de compte utilisateur
# -------------------------
@app.delete("/me", status_code=status.HTTP_204_NO_CONTENT)
def delete_account(user: User = Depends(get_current_user)):
    db = SessionLocal()

    # Supprimer toutes les conversations et messages liés à l'utilisateur
    db.query(Message).join(Conversation).filter(Conversation.user_id == user.id).delete(synchronize_session=False)
    db.query(Conversation).filter(Conversation.user_id == user.id).delete(synchronize_session=False)

    # Supprimer l'utilisateur
    db.delete(user)
    db.commit()

    return {"status": "ok", "message": "Compte supprimé définitivement"}
@app.get("/")
def root():
    return {"message": "Bienvenue sur l'API Chatbot SAV 🚀. Allez sur /docs pour la documentation."}

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],  # frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
