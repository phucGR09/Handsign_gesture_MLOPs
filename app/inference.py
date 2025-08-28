import onnxruntime as ort
import numpy as np, cv2, time

class YoloONNX:
    def __init__(self, path):
        providers = ['CUDAExecutionProvider','CPUExecutionProvider']
        self.session = ort.InferenceSession(path, providers=providers)

    def preprocess(self, img_bgr, size=640):
        img = cv2.resize(img_bgr, (size,size))
        img = img[:, :, ::-1].transpose(2,0,1).astype(np.float32) / 255.0
        return np.expand_dims(img, 0)

    def __call__(self, img_bgr):
        x = self.preprocess(img_bgr)
        t0 = time.time()
        out = self.session.run(None, {"images": x})[0]
        latency = (time.time()-t0)*1000
        # TODO: post-processing NMS → boxes, scores, classes
        return out, latency
