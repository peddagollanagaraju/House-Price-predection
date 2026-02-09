from src.train import train
from src.predict import predict
from src.evaluate import evaluate

if __name__  == '__main__':
    X_test, y_test, model = train("config/config.yaml")
    evaluate(model, X_test, y_test)
    predict('config/config.yaml')