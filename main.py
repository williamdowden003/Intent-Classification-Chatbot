
import joblib

responses={
"greeting":"Hello! How can I help you?",
"goodbye":"Goodbye!",
"hours":"Business hours are 9 AM - 5 PM.",
"location":"We are located at our main office.",
"contact":"Please email support@example.com.",
"support":"Please explain your issue.",
"thanks":"You're welcome!"
}

model=joblib.load("intent_model.joblib")

print("Type quit to exit.")
while True:
    msg=input("You: ")
    if msg.lower()=="quit":
        break
    intent=model.predict([msg])[0]
    print("Intent:",intent)
    print("Bot:",responses.get(intent,"I don't understand."))
