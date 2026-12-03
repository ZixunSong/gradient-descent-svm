# Gradient descent and a linear SVM

A Jupyter notebook that implements numerical gradient descent for functions of two variables and then fits a linear support vector machine on simulated 2D data.

This is a UCL MATH0011 group project, packaged so it can be shared on GitHub. The optimiser used for the SVM is SciPy's `minimize`, not a solver written from scratch.

## What this project does

**Gradient descent.** The notebook approximates the gradient of a function $F:\mathbb{R}^2\to\mathbb{R}$ with forward finite differences and uses that approximation to run gradient descent. Trajectories are plotted, including a path on a simple quadratic $g(x,y)=x^2+2y^2$ and a path on Himmelblau's function overlaid on a contour plot.

**Linear SVM.** Two clouds of labelled 2D points are simulated. A linear SVM is fitted by minimising a hinge-loss objective with `scipy.optimize.minimize`. The decision boundary and the two margin lines are then plotted.

## How to run it

The notebook is `gradient_descent_svm.ipynb`.

```bash
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook gradient_descent_svm.ipynb
```

You can also use `jupyter lab` instead of `jupyter notebook`. The dependencies are NumPy, SciPy, Matplotlib, and Jupyter.

## Results and what I learned

These remarks are taken only from what the notebook actually computes and plots. No classification accuracy is reported in the notebook, so none is claimed here.

- For $F(x,y)=xy+x^2+2y+3$, the exact gradient is $\nabla F(x,y)=(y+2x,\,x+2)$. At $(-3,3)$, with a step $h=10^{-8}$, `approx_grad` printed approximately `[-3.00000007, -0.99999991]`, close to the exact value $(-3,-1)$.
- Gradient descent on $g(x,y)=x^2+2y^2$ from $(1,-1)$, with step size $k=0.2$, difference step $h=0.1$, and $N=10$ iterates, is plotted and moves towards the origin, the unique minimum of $g$.
- A filled contour plot of Himmelblau's function $g(x,y)=(x^2+y-11)^2+(x+y^2-6)^2$ is drawn on $[-5,5]^2$. A 200-step descent starting at $(0,-3)$ with step size $0.01$ ended at $(3.5450,-1.5669)$, where the notebook printed a function value of $0.0000$. That later trajectory is computed with a separate central-difference loop, not by calling the earlier `approx_grad` and `gradient_descent_sequence` functions.
- Twenty points of each label are plotted around $(0,1)$ and $(1,0)$: first with spread $0.12$ (the two clouds are well separated) and then with spread $1.0$ (they overlap).
- As a check of `scipy.optimize.minimize`, a simple quadratic with known minimum value $2$ at $(3,7)$ was minimised. The solver reported `Success: True`, a minimum value of about $2.0000000000078884$, and a point of about $[2.99999757,\,7.00000141]$.
- `svm_demo(20, [0, 1], [1, 0], 0.8)` plots two overlapping clouds together with a fitted decision boundary and margins. The final objective used in that demonstration is $\tfrac12\|\mathbf{w}\|^2 + 10\sum_i \max(0,1-y_i(\mathbf{w}^\top\mathbf{x}_i-b))$, which is a different parameterisation from the earlier `loss` function in the notebook (that earlier version used $\lambda=0.01$ and an average of the hinge terms). The notebook does not score the fitted classifier, and some points need not lie outside the margins.

What this made concrete: a finite-difference gradient is enough to run a basic descent method; on a function with several local minima the path depends on the starting point and the step size; and a linear SVM on 2D data can be obtained by handing a hinge-loss objective to SciPy's minimiser rather than by writing an optimiser from scratch.

## Contributions

UCL MATH0011 group project. Zixun Song wrote Parts 1 and 2 (gradient descent and plotting) and contributed to the later parts, which were developed collaboratively with teammates.
