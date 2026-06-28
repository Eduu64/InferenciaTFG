import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

def predict_image(model_path, img_path, img_size=(224, 224)):
    try:
        img = image.load_img(img_path, target_size=img_size)
        img_array = image.img_to_array(img)
        img_batch = np.expand_dims(img_array, axis=0)

        interp = tf.lite.Interpreter(model_path=model_path)
        interp.allocate_tensors()
        inp_det = interp.get_input_details()[0]
        out_det = interp.get_output_details()[0]

        img_in = img_batch.astype(inp_det["dtype"])
        if inp_det["dtype"] in [np.uint8, np.int8]:
            sc, zp = inp_det["quantization"]
            img_in = np.clip(np.round(img_batch / (sc or 1.0) + zp), 0, 255).astype(inp_det["dtype"])

        interp.set_tensor(inp_det["index"], img_in)
        interp.invoke()
        prediction = interp.get_tensor(out_det["index"])[0]

        prob_fire = float(prediction[0])
        label = "FUEGO" if prob_fire >= 0.5 else "NO FUEGO"
        conf  = prob_fire if prob_fire >= 0.5 else 1 - prob_fire

        print(f"Raw: fire={prob_fire:.4f}, nofire={1-prob_fire:.4f}")
        print(f" {label}  ({conf*100:.2f}% confianza)")

        plt.imshow(img)
        plt.title(f"{label} ({conf*100:.2f}%)")
        plt.axis("off")
        plt.show()

    except Exception as e:
        print(f"Error: {e}")


predict_image("/content/MobileNetV3_fp16.tflite", "/content/TORRE_MOEVE_2.jpg")
