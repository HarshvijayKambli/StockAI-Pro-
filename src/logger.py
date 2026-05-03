import logging

logging.basicConfig(filename="app.log", level=logging.INFO)

def log(message):
    logging.info(message)