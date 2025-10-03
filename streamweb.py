import streamlit as st
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import pandas as pd 
import numpy as np
import time

st.title("Next-word Prediction App")
st.subheader("This is a simple next-word prediction app using Streamlit.")
model_path = "./results"
tokenizer = GPT2Tokenizer.from_pretrained(model_path)
model = GPT2LMHeadModel.from_pretrained(model_path)
max_length = st.slider("Max length", min_value=20, max_value=200, value=100)
if st.button("Generate"):
    if prompt.strip() == "":
        st.warning("Please enter a prompt!")
    else:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            temperature=0.8
        )
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        st.write(generated_text)

