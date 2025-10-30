## 1:11 min porjonto 

import gradio as gr 
import pandas as pd
import numpy as np 
import joblib as jb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns 
import os 


saved_model_dir=r"./Saved models "

# load models 

scalar= jb.load(os.path.join(saved_model_dir , "scaler.pkl"))
linear_model=  jb.load(os.path.join(saved_model_dir , "linear_model.pkl"))
poly_model= jb.load(os.path.join(saved_model_dir , "poly_Linear_model.pkl"))
logistic= jb.load(os.path.join(saved_model_dir , "logistic_model.pkl"))
rf=jb.load(os.path.join(saved_model_dir , "Randomforest_model.pkl"))



# function for   
def predict_aqi(pm25,pm10,no2,co,temp,humidity):
    input_data = pd.DataFrame (
    data=[[pm25, pm10, no2, co, temp, humidity]],
    columns=['PM2.5', 'PM10', 'NO2', 'CO', 'Temperature', 'Humidity'] )

    input_scaled= scalar.transform (input_data)
    #regression prediction 
    linear_pred= float(linear_model.predict(input_scaled)[0])
    poly_pred = float(poly_model.predict(input_scaled)[0])

    # classification prediction 
    logistic_pred= logistic.predict(input_scaled)[0]
    rf_pred = rf.predict(input_scaled)[0]

    # create performance plot 
    models =["Linear ", "Polynomial "]
    predictions=[linear_pred, poly_pred]
    
    fig, ax = plt.subplots(figsize=(8,4))
    sns.barplot(x=models, y=predictions, ax=ax)
    ax.set_title("AQI Predictions by model")
    ax.set_ylabel("Predictions AQI")
    plt.tight_layout()
    
    # Save to a specific path
    plot_path = "aqi_vs_model_plot.png"
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close(fig)

    # print predictions 
    output_text =(
        f"Linear regression AQI : {linear_pred: .2f} \n"
        f"Polynomial Regression AQI : {poly_pred: .2f}\n "
        f"Logistic Classification : {'Safe' if logistic_pred == 0 else 'Unsafe ' } \n"
        f"Random Forest Classification : {'Safe' if rf_pred == 0 else 'Unsafe ' } \n"
    )
    
    return  output_text, plot_path


if __name__ == '__main__' :
   
    iface =gr.Interface(
        fn=predict_aqi, 
        inputs=[
            gr.Slider(minimum=0 , maximum=200 ,label="PM2.5 (microgram/m^3)", value=50),
            gr.Slider(minimum=0 , maximum=300 ,label="PM10 (microgram/m^3)", value=80),
            gr.Slider(minimum=0 , maximum=100 ,label="NO2 (microgram/m^3)", value=20),
            gr.Slider(minimum=0 , maximum=10 ,label="CO (microgram/m^3)", value=1),
            gr.Slider(minimum= -10 , maximum= 40 ,label="Temperature (degree C)", value=20),
            gr.Slider(minimum=0 , maximum=100 ,label="Humidity (%)", value=50)

        ],
        outputs=[ 
            gr.Textbox(label="Predictions "),
            gr.Image(label="Model Comparison Plot"),
        ],
        title="Air Quality Prediction and classification " ,
        description="Enter pollutant levels and weather conditions to predict AQI and classify air quality  "
    )
                         
    iface.launch(share=False)