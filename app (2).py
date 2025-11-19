

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np
import math
from typing import Callable, Tuple, List
from dataclasses import dataclass


@dataclass
class IterationData:
    """Data structure for storing iteration details"""
    iteration: int
    approximation: float
    f_value: float
    error: float


class RootFindingMethod:
    """Base class for all root-finding methods"""
    
    def __init__(self, function: Callable, tolerance: float = 1e-6, max_iterations: int = 100):
        self.function = function
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.iterations_data: List[IterationData] = []
        self.root = None
        self.error = None
        self.iterations_count = 0


class BisectionMethod(RootFindingMethod):
    """Bisection Method"""
    
    def solve(self, a: float, b: float) -> Tuple[float, float, int, List[IterationData]]:
        if self.function(a) * self.function(b) >= 0:
            raise ValueError("Function must have opposite signs at endpoints a and b")
        
        self.iterations_data = []
        iteration = 0
        
        while abs(b - a) > self.tolerance and iteration < self.max_iterations:
            c = (a + b) / 2
            f_c = self.function(c)
            error = abs(b - a) / 2
            
            self.iterations_data.append(IterationData(
                iteration=iteration + 1,
                approximation=c,
                f_value=f_c,
                error=error
            ))
            
            if f_c == 0:
                break
            elif self.function(a) * f_c < 0:
                b = c
            else:
                a = c
            
            iteration += 1
        
        self.root = (a + b) / 2
        self.error = abs(b - a) / 2
        self.iterations_count = iteration
        
        return self.root, self.error, self.iterations_count, self.iterations_data


class RegulaFalsiMethod(RootFindingMethod):
    """Regula Falsi (False Position) Method"""
    
    def solve(self, a: float, b: float) -> Tuple[float, float, int, List[IterationData]]:
        if self.function(a) * self.function(b) >= 0:
            raise ValueError("Function must have opposite signs at endpoints a and b")
        
        self.iterations_data = []
        iteration = 0
        prev_c = a
        
        while iteration < self.max_iterations:
            f_a = self.function(a)
            f_b = self.function(b)
            
            if f_a == f_b:
                break
            
            c = a - (f_a * (b - a)) / (f_b - f_a)
            f_c = self.function(c)
            error = abs(c - prev_c)
            
            self.iterations_data.append(IterationData(
                iteration=iteration + 1,
                approximation=c,
                f_value=f_c,
                error=error
            ))
            
            if abs(f_c) < self.tolerance or error < self.tolerance:
                break
            
            if f_a * f_c < 0:
                b = c
            else:
                a = c
            
            prev_c = c
            iteration += 1
        
        self.root = c
        self.error = abs(f_c)
        self.iterations_count = iteration
        
        return self.root, self.error, self.iterations_count, self.iterations_data


class SecantMethod(RootFindingMethod):
    """Secant Method"""
    
    def solve(self, x0: float, x1: float) -> Tuple[float, float, int, List[IterationData]]:
        self.iterations_data = []
        iteration = 0
        
        f_x0 = self.function(x0)
        f_x1 = self.function(x1)
        
        while iteration < self.max_iterations:
            if abs(f_x1 - f_x0) < 1e-12:
                break
            
            x2 = x1 - (f_x1 * (x1 - x0)) / (f_x1 - f_x0)
            f_x2 = self.function(x2)
            error = abs(x2 - x1)
            
            self.iterations_data.append(IterationData(
                iteration=iteration + 1,
                approximation=x2,
                f_value=f_x2,
                error=error
            ))
            
            if abs(f_x2) < self.tolerance or error < self.tolerance:
                break
            
            x0, f_x0 = x1, f_x1
            x1, f_x1 = x2, f_x2
            iteration += 1
        
        self.root = x2
        self.error = abs(f_x2)
        self.iterations_count = iteration
        
        return self.root, self.error, self.iterations_count, self.iterations_data


class NewtonRaphsonMethod(RootFindingMethod):
    """Newton-Raphson Method"""
    
    def __init__(self, function: Callable, derivative: Callable, tolerance: float = 1e-6, max_iterations: int = 100):
        super().__init__(function, tolerance, max_iterations)
        self.derivative = derivative
    
    def solve(self, x0: float) -> Tuple[float, float, int, List[IterationData]]:
        self.iterations_data = []
        iteration = 0
        x = x0
        
        while iteration < self.max_iterations:
            f_x = self.function(x)
            df_x = self.derivative(x)
            
            if abs(df_x) < 1e-12:
                raise ValueError("Derivative too close to zero")
            
            x_new = x - f_x / df_x
            error = abs(x_new - x)
            
            self.iterations_data.append(IterationData(
                iteration=iteration + 1,
                approximation=x_new,
                f_value=self.function(x_new),
                error=error
            ))
            
            if error < self.tolerance or abs(f_x) < self.tolerance:
                break
            
            x = x_new
            iteration += 1
        
        self.root = x
        self.error = abs(self.function(x))
        self.iterations_count = iteration
        
        return self.root, self.error, self.iterations_count, self.iterations_data


class FixedPointIterationMethod(RootFindingMethod):
    """Fixed Point Iteration Method"""
    
    def __init__(self, function: Callable, g_function: Callable, tolerance: float = 1e-6, max_iterations: int = 100):
        super().__init__(function, tolerance, max_iterations)
        self.g_function = g_function
    
    def solve(self, x0: float) -> Tuple[float, float, int, List[IterationData]]:
        self.iterations_data = []
        iteration = 0
        x = x0
        
        while iteration < self.max_iterations:
            x_new = self.g_function(x)
            error = abs(x_new - x)
            
            self.iterations_data.append(IterationData(
                iteration=iteration + 1,
                approximation=x_new,
                f_value=self.function(x_new),
                error=error
            ))
            
            if error < self.tolerance:
                break
            
            x = x_new
            iteration += 1
        
        self.root = x_new
        self.error = abs(self.function(x_new))
        self.iterations_count = iteration
        
        return self.root, self.error, self.iterations_count, self.iterations_data


class ModifiedSecantMethod(RootFindingMethod):
    """Modified Secant Method"""
    
    def solve(self, x0: float, h: float = 0.01) -> Tuple[float, float, int, List[IterationData]]:
        self.iterations_data = []
        iteration = 0
        x = x0
        
        while iteration < self.max_iterations:
            f_x = self.function(x)
            f_x_plus_h = self.function(x + h * x)
            
            denominator = f_x_plus_h - f_x
            if abs(denominator) < 1e-12:
                break
            
            x_new = x - (h * x * f_x) / denominator
            error = abs(x_new - x)
            
            self.iterations_data.append(IterationData(
                iteration=iteration + 1,
                approximation=x_new,
                f_value=self.function(x_new),
                error=error
            ))
            
            if error < self.tolerance or abs(self.function(x_new)) < self.tolerance:
                break
            
            x = x_new
            iteration += 1
        
        self.root = x_new
        self.error = abs(self.function(x_new))
        self.iterations_count = iteration
        
        return self.root, self.error, self.iterations_count, self.iterations_data


def safe_eval(func_str: str, x: float) -> float:
    """Safely evaluate mathematical expression"""
    try:
        safe_dict = {
            'sin': math.sin, 'cos': math.cos, 'tan': math.tan,
            'exp': math.exp, 'log': math.log, 'sqrt': math.sqrt,
            'pi': math.pi, 'e': math.e, 'abs': abs
        }
        return eval(func_str, {"__builtins__": {}}, {**safe_dict, 'x': x})
    except Exception as e:
        raise ValueError(f"Error evaluating function: {str(e)}")


def plot_function(func_str: str, x_min: float, x_max: float, root: float = None, method_name: str = ""):
    """Plot the function and mark the root"""
    try:
        x_vals = np.linspace(x_min, x_max, 1000)
        y_vals = [safe_eval(func_str, x) for x in x_vals]
        
        fig = go.Figure()
        
        # Plot function
        fig.add_trace(go.Scatter(x=x_vals, y=y_vals, mode='lines', name='f(x)',
                                line=dict(color='blue', width=2)))
        
        # Plot x-axis
        fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
        
        # Mark root if found
        if root is not None:
            fig.add_trace(go.Scatter(x=[root], y=[safe_eval(func_str, root)], 
                                    mode='markers', name='Root',
                                    marker=dict(size=10, color='red')))
        
        fig.update_layout(
            title=f"Function Plot - {method_name}",
            xaxis_title="x",
            yaxis_title="f(x)",
            height=400,
            hovermode='x unified'
        )
        
        return fig
    except Exception as e:
        st.error(f"Error plotting function: {str(e)}")
        return None


def main():
    """Main Streamlit application"""
    st.set_page_config(page_title="ZOF Solver", layout="wide")
    
    st.title("🔢 Zero of Functions (ZOF) Solver")
    st.markdown("### Numerical Methods for Finding Roots of Nonlinear Equations")
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    
    method_choice = st.sidebar.selectbox(
        "Select Method",
        ["Bisection", "Regula Falsi", "Secant", "Newton-Raphson", 
         "Fixed Point Iteration", "Modified Secant"]
    )
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📋 Input Parameters")
        
        func_str = st.text_input(
            "Enter function f(x)",
            value="x**2 - 4",
            help="Example: x**2 - 4, sin(x) - x/2, exp(x) - 3"
        )
        
        tolerance = st.number_input(
            "Tolerance",
            value=1e-6,
            format="%.2e",
            min_value=1e-10,
            max_value=1e-2
        )
        
        max_iterations = st.number_input(
            "Maximum Iterations",
            value=100,
            min_value=10,
            max_value=1000
        )
        
        st.markdown("---")
        st.subheader("Method Parameters")
        
        # Method-specific parameters
        if method_choice in ["Bisection", "Regula Falsi"]:
            col_a, col_b = st.columns(2)
            with col_a:
                a = st.number_input("Left endpoint (a)", value=-5.0)
            with col_b:
                b = st.number_input("Right endpoint (b)", value=5.0)
            params = {'a': a, 'b': b}
        
        elif method_choice in ["Secant"]:
            col_x0, col_x1 = st.columns(2)
            with col_x0:
                x0 = st.number_input("Initial guess x0", value=-5.0)
            with col_x1:
                x1 = st.number_input("Initial guess x1", value=5.0)
            params = {'x0': x0, 'x1': x1}
        
        elif method_choice == "Newton-Raphson":
            col_x0, col_df = st.columns([1, 2])
            with col_x0:
                x0 = st.number_input("Initial guess x0", value=3.0)
            with col_df:
                df_str = st.text_input(
                    "Derivative f'(x)",
                    value="2*x",
                    help="Example: 2*x for f(x)=x²-4"
                )
            params = {'x0': x0, 'df_str': df_str}
        
        elif method_choice == "Fixed Point Iteration":
            col_x0, col_g = st.columns([1, 2])
            with col_x0:
                x0 = st.number_input("Initial guess x0", value=2.0)
            with col_g:
                g_str = st.text_input(
                    "Iteration function g(x)",
                    value="sqrt(x + 4)",
                    help="Where f(x) = x - g(x). Example: sqrt(4+x) for f(x)=x²-4"
                )
            params = {'x0': x0, 'g_str': g_str}
        
        elif method_choice == "Modified Secant":
            col_x0, col_h = st.columns(2)
            with col_x0:
                x0 = st.number_input("Initial guess x0", value=2.0)
            with col_h:
                h = st.number_input("Perturbation h", value=0.01, min_value=0.001, max_value=0.1)
            params = {'x0': x0, 'h': h}
    
    with col2:
        st.subheader("📈 Results")
        
        if st.button("🚀 Solve", key="solve_button", use_container_width=True):
            try:
                # Parse function
                f = lambda x: safe_eval(func_str, x)
                
                # Create and solve
                if method_choice == "Bisection":
                    method = BisectionMethod(f, tolerance, max_iterations)
                    root, error, iterations, data = method.solve(params['a'], params['b'])
                
                elif method_choice == "Regula Falsi":
                    method = RegulaFalsiMethod(f, tolerance, max_iterations)
                    root, error, iterations, data = method.solve(params['a'], params['b'])
                
                elif method_choice == "Secant":
                    method = SecantMethod(f, tolerance, max_iterations)
                    root, error, iterations, data = method.solve(params['x0'], params['x1'])
                
                elif method_choice == "Newton-Raphson":
                    df = lambda x: safe_eval(params['df_str'], x)
                    method = NewtonRaphsonMethod(f, df, tolerance, max_iterations)
                    root, error, iterations, data = method.solve(params['x0'])
                
                elif method_choice == "Fixed Point Iteration":
                    g = lambda x: safe_eval(params['g_str'], x)
                    method = FixedPointIterationMethod(f, g, tolerance, max_iterations)
                    root, error, iterations, data = method.solve(params['x0'])
                
                elif method_choice == "Modified Secant":
                    method = ModifiedSecantMethod(f, tolerance, max_iterations)
                    root, error, iterations, data = method.solve(params['x0'], params['h'])
                
                # Display results
                st.success("✅ Solution Found!")
                
                col_root, col_error, col_iter = st.columns(3)
                with col_root:
                    st.metric("Root (x)", f"{root:.10f}")
                with col_error:
                    st.metric("Error", f"{error:.2e}")
                with col_iter:
                    st.metric("Iterations", iterations)
                
                # Iterations table
                st.subheader("📋 Iteration Details")
                df_iterations = pd.DataFrame([
                    {
                        'Iteration': d.iteration,
                        'Approximation': f"{d.approximation:.10f}",
                        'f(x)': f"{d.f_value:.10e}",
                        'Error': f"{d.error:.10e}"
                    }
                    for d in data
                ])
                st.dataframe(df_iterations, use_container_width=True)
                
                # Plot
                st.subheader("📊 Visualization")
                x_min = min(params.get('a', params.get('x0', 0)) - 5, -5)
                x_max = max(params.get('b', params.get('x0', 0)) + 5, 5)
                fig = plot_function(func_str, x_min, x_max, root, method_choice)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                
                # Convergence plot
                st.subheader("📉 Convergence Analysis")
                if len(data) > 1:
                    conv_fig = go.Figure()
                    iterations_list = [d.iteration for d in data]
                    errors_list = [d.error for d in data]
                    
                    conv_fig.add_trace(go.Scatter(
                        x=iterations_list, y=errors_list,
                        mode='lines+markers',
                        name='Error',
                        line=dict(color='green', width=2)
                    ))
                    
                    conv_fig.update_layout(
                        title="Error Convergence",
                        xaxis_title="Iteration",
                        yaxis_title="Error (log scale)",
                        yaxis_type="log",
                        height=400
                    )
                    
                    st.plotly_chart(conv_fig, use_container_width=True)
            
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
    
    # Information section
    st.markdown("---")
    st.subheader("ℹ️ Method Information")
    
    methods_info = {
        "Bisection": "Bracket method. Requires opposite signs at endpoints. Guaranteed convergence.",
        "Regula Falsi": "Similar to bisection but uses linear interpolation instead of midpoint.",
        "Secant": "Two-point method. Fast convergence without requiring derivatives.",
        "Newton-Raphson": "One-point method. Requires derivative. Fastest convergence if initial guess is good.",
        "Fixed Point Iteration": "Transforms f(x)=0 to x=g(x). Convergence depends on g'(x).",
        "Modified Secant": "Uses perturbation instead of second initial guess."
    }
    
    st.info(methods_info.get(method_choice, ""))


if __name__ == "__main__":
    main()
