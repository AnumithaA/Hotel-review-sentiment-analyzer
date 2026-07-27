# AI Powered Hotel Review Intelligence System

## Overview

The AI-Powered Hotel Review Intelligence System is a web application that helps analyze hotel reviews using Generative AI. Instead of manually going through hundreds of customer reviews, users can upload a dataset and receive a concise summary of customer opinions, common complaints, positive feedback, and suggestions for improvement.

The project uses the Groq API with the Llama 3 model to understand the context of reviews and generate meaningful insights through an easy-to-use Streamlit interface.

---

## Features

* Upload hotel review datasets in CSV format
* AI-generated summary of customer feedback
* Sentiment analysis of reviews
* Identification of common positive and negative themes
* Visualization of review sentiments
* Interactive web interface built with Streamlit
* Fast response using the Groq API

---

## Tech Stack

* **Language:** Python
* **Frontend:** Streamlit
* **AI Model:** Llama 3 (via Groq API)
* **Libraries:** Pandas, NumPy, python-dotenv

---

## How It Works

1. Upload a CSV file containing hotel reviews.
2. The application reads and processes the review data.
3. The reviews are sent to the Llama 3 model through the Groq API.
4. The model analyzes the reviews and generates:

   * A summary of customer feedback
   * Overall sentiment
   * Frequently mentioned positives
   * Common complaints
   * Suggestions for improvement
5. The results are displayed on the Streamlit dashboard.

---

## Installation

Clone the repository

```bash
git clone https://github.com/your-username/Hotel-Review-Intelligence System.git
```

Move into the project directory

```bash
cd Hotel-Review-Intelligence System
```

Install the required packages

```bash
pip install -r requirements.txt
```

Create a `.env` file and add your Groq API key

```text
GROQ_API_KEY=your_api_key_here
```

Run the application

```bash
streamlit run app.py
```

---

## Project Structure

```text
AI Powered Hotel Review Intelligence System/
│
├── app.py
├── requirements.txt
├── README.md
├── .env
└── data/
```

---

## Future Improvements

* Support for reviews from multiple platforms
* Multi-language review analysis
* Downloadable reports
* Better visualizations and analytics dashboard
* Aspect-based sentiment analysis

---

## Author

**Anumitha Asokan**
