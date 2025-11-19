
import math
from abc import ABC, abstractmethod
from typing import Callable, Tuple, List, Dict
from dataclasses import dataclass


@dataclass
class IterationData:
    """Data structure for storing iteration details"""
    iteration: int
    approximation: float
    f_value: float
    error: float
    notes: str = ""


class RootFindingMethod(ABC):
    """Abstract base class for all root-finding methods"""
    
    def __init__(self, function: Callable, tolerance: float = 1e-6, max_iterations: int = 100):
        self.function = function
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.iterations_data: List[IterationData] = []
        self.root = None
        self.error = None
        self.iterations_count = 0
    
    @abstractmethod
    def solve(self, **kwargs) -> Tuple[float, float, int, List[IterationData]]:
        """Solve for root. Returns (root, error, iterations_count, iterations_data)"""
        pass
    
    def display_results(self):
        """Display iteration details and final results"""
        print("\n" + "="*80)
        print(f"Method: {self.__class__.__name__}")
        print("="*80)
        print(f"{'Iteration':<12} {'Approximation':<20} {'f(x)':<20} {'Error':<15}")
        print("-"*80)
        
        for data in self.iterations_data:
            print(f"{data.iteration:<12} {data.approximation:<20.10f} {data.f_value:<20.10e} {data.error:<15.10e}")
        
        print("="*80)
        print(f"Final Root: {self.root:.10f}")
        print(f"Final Error: {self.error:.10e}")
        print(f"Total Iterations: {self.iterations_count}")
        print(f"Tolerance: {self.tolerance}")
        print("="*80 + "\n")


class BisectionMethod(RootFindingMethod):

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
    """Newton-Raphson Method - Requires derivative"""
    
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
                print("Derivative too close to zero")
                break
            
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


def parse_function_string(func_str: str) -> Callable:

    def f(x):
        try:
            return eval(func_str, {"__builtins__": {}}, {"x": x, "sin": math.sin, "cos": math.cos, 
                                                         "tan": math.tan, "exp": math.exp, "log": math.log,
                                                         "sqrt": math.sqrt, "pi": math.pi, "e": math.e})
        except Exception as e:
            raise ValueError(f"Error evaluating function: {e}")
    
    return f


def main():
    """Main CLI interface"""
    print("\n" + "="*80)
    print("ZERO OF FUNCTIONS (ZOF) SOLVER - NUMERICAL METHODS")
    print("="*80 + "\n")
    
    func_str = input("Enter the function f(x) (e.g., x**2 - 4, sin(x) - x/2): ")
    f = parse_function_string(func_str)
    
    tolerance = float(input("Enter tolerance (default 1e-6): ") or "1e-6")
    max_iterations = int(input("Enter maximum iterations (default 100): ") or "100")
    
    print("\nAvailable Methods:")
    print("1. Bisection Method")
    print("2. Regula Falsi (False Position) Method")
    print("3. Secant Method")
    print("4. Newton-Raphson Method")
    print("5. Fixed Point Iteration Method")
    print("6. Modified Secant Method")
    
    choice = input("\nSelect method (1-6): ")
    
    try:
        if choice == "1":
            a = float(input("Enter left endpoint (a): "))
            b = float(input("Enter right endpoint (b): "))
            method = BisectionMethod(f, tolerance, max_iterations)
            root, error, iterations, data = method.solve(a, b)
            method.display_results()
        
        elif choice == "2":
            a = float(input("Enter left endpoint (a): "))
            b = float(input("Enter right endpoint (b): "))
            method = RegulaFalsiMethod(f, tolerance, max_iterations)
            root, error, iterations, data = method.solve(a, b)
            method.display_results()
        
        elif choice == "3":
            x0 = float(input("Enter first initial guess (x0): "))
            x1 = float(input("Enter second initial guess (x1): "))
            method = SecantMethod(f, tolerance, max_iterations)
            root, error, iterations, data = method.solve(x0, x1)
            method.display_results()
        
        elif choice == "4":
            x0 = float(input("Enter initial guess (x0): "))
            df_str = input("Enter derivative f'(x): ")
            df = parse_function_string(df_str)
            method = NewtonRaphsonMethod(f, df, tolerance, max_iterations)
            root, error, iterations, data = method.solve(x0)
            method.display_results()
        
        elif choice == "5":
            x0 = float(input("Enter initial guess (x0): "))
            g_str = input("Enter iteration function g(x): ")
            g = parse_function_string(g_str)
            method = FixedPointIterationMethod(f, g, tolerance, max_iterations)
            root, error, iterations, data = method.solve(x0)
            method.display_results()
        
        elif choice == "6":
            x0 = float(input("Enter initial guess (x0): "))
            h = float(input("Enter perturbation parameter h (default 0.01): ") or "0.01")
            method = ModifiedSecantMethod(f, tolerance, max_iterations)
            root, error, iterations, data = method.solve(x0, h)
            method.display_results()
        
        else:
            print("Invalid choice!")
    
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
