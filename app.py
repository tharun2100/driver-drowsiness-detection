"""Placeholder Flask entry point for future project integration."""

from flask import Flask, render_template

app = Flask(__name__)


@app.get("/")
def home() -> str:
    return render_template("index.html")


if __name__ == "__main__":
    app.run()
