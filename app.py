from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")
encoders = joblib.load("encoder.pkl")


@app.route('/')
def home():
    return render_template(
        "index.html",
        companies=encoders['Company'].classes_,
        types=encoders['TypeName'].classes_,
        screens=encoders['ScreenResolution'].classes_,
        cpus=encoders['Cpu'].classes_,
        memories=encoders['Memory'].classes_,
        gpus=encoders['Gpu'].classes_,
        os_list=encoders['OpSys'].classes_
    )


@app.route('/predict', methods=['POST'])
def predict():

    company = request.form['Company']
    typename = request.form['TypeName']
    inches = float(request.form['Inches'])
    screen = request.form['ScreenResolution']
    cpu = request.form['Cpu']
    ram = int(request.form['Ram'])
    memory = request.form['Memory']
    gpu = request.form['Gpu']
    os = request.form['OpSys']
    weight = float(request.form['Weight'])

    company = encoders['Company'].transform([company])[0]
    typename = encoders['TypeName'].transform([typename])[0]
    screen = encoders['ScreenResolution'].transform([screen])[0]
    cpu = encoders['Cpu'].transform([cpu])[0]
    memory = encoders['Memory'].transform([memory])[0]
    gpu = encoders['Gpu'].transform([gpu])[0]
    os = encoders['OpSys'].transform([os])[0]

    features = np.array([[
        company,
        typename,
        inches,
        screen,
        cpu,
        ram,
        memory,
        gpu,
        os,
        weight
    ]])

    prediction = model.predict(features)[0]

    return render_template(
        "index.html",
        prediction_text=f"Predicted Price : ₹ {round(prediction,2)}",
        companies=encoders['Company'].classes_,
        types=encoders['TypeName'].classes_,
        screens=encoders['ScreenResolution'].classes_,
        cpus=encoders['Cpu'].classes_,
        memories=encoders['Memory'].classes_,
        gpus=encoders['Gpu'].classes_,
        os_list=encoders['OpSys'].classes_
    )


if __name__ == '__main__':
    app.run(debug=True)