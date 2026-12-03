# Gradient Descent Visualizer

An interactive project that shows how **gradient descent** finds minima of functions, built for our Multivariable Calculus course at Salim Habib University (SHU).

🔗 **Live demo:** https://areesha-amr.github.io/gradient-descent-visualizer/

## What is gradient descent?

Gradient descent finds the minimum of a function by repeatedly stepping in the direction of the negative gradient (the direction of steepest descent):

```
p_new = p_old - α · ∇f(p_old)
```

where `α` is the learning rate and `∇f` is the gradient of the function.

## Features

### Python experiments (`gradient_descent.py`)
- Gradient descent on four surfaces: a round bowl, a stretched bowl, the Rosenbrock narrow valley, and a saddle surface
- Animated GIFs of the descent path over contour plots
- Experiments on the effect of the learning rate and the starting point
- Line fitting (`y = mx + b`) using gradient descent, compared against NumPy's exact least-squares fit

### Interactive web visualiser (`index.html`)
- **Dashboard:** summary of the current fit
- **Live Descent:** watch gradient descent run on different surfaces with adjustable learning rate
- **Line Fitting:** fit a line to data step by step
- **Dataset Editor:** edit, add, or import your own data (CSV)
- **Theory Notes:** the math behind the method
- **Hub Location (Map):** gradient descent on a real map. Add cities with their populations, import a cities CSV, search for places, and switch between map styles
- **Gemini Chat:** an AI tutor limited to gradient descent and this project

## Project structure

```
gradient-descent-visualizer/
├── index.html           # Web visualiser (runs in the browser)
├── index_v1.html        # Original submitted version
├── gradient_descent.py  # Python experiments and animations
├── server.py            # Optional local server
├── example.env          # Template for your own .env file
└── README.md
```

## How to run

### Option 1: Online
Open the live demo link above. No installation needed.

### Option 2: Python experiments
1. Install Python 3 and the required libraries:
   ```bash
   pip install numpy matplotlib pillow
   ```
2. Run:
   ```bash
   python gradient_descent.py
   ```
3. Results (GIFs and plots) are saved in the `output` folder.

Optional: put a two-column `data.csv` (x, y) next to the script to fit your own data. Without it, the script uses demo data.

### Option 3: Web visualiser locally
```bash
python server.py
```
Then open `http://localhost:8001`.

## Using the Gemini Chat

- **On the live site:** paste your own free Gemini API key into the box on the Gemini Chat page. The key stays in your browser and is sent only to Google.
- **Running locally:** copy `example.env` to a new file named `.env` and put your key inside:
  ```
  GEMINI_API_KEY=your_key_here
  ```
  `server.py` will load it automatically. Never upload your `.env` file (it is listed in `.gitignore`).

Get a free key from [Google AI Studio](https://aistudio.google.com/).

## Tools and technologies

Python, NumPy, Matplotlib, Pillow, HTML/CSS/JavaScript, Chart.js, Leaflet (maps), Google Gemini API

## License

This project was created for educational purposes.
## License

This project was created for educational purposes.
