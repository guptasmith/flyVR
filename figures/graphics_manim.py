%%manim -qm -v WARNING FlyTrajectory

from manim import *
import pandas as pd
import numpy as np

class FlyTrajectory(Scene):
    def construct(self):
        # --- 1. SETUP THE VR ARENA ---
        # We create axes from 0 to 1000 to match your data
        arena = Axes(
            x_range=[0, 1000, 200],
            y_range=[0, 1000, 200],
            x_length=6, # Physical width on the video screen
            y_length=6, # Physical height on the video screen
            axis_config={"color": BLUE, "include_numbers": True},
        )
        
        # Add a subtle cross at the 500,500 center point
        center_cross = Cross(scale_factor=0.2, stroke_width=2).move_to(arena.c2p(500, 500))
        
        # Animate the arena appearing
        self.play(Create(arena), Create(center_cross), run_time=2)

        # --- 2. LOAD YOUR DATA ---
        # Using fly362 as the test case based on your previous logs
        file_path = "/content/drive/Othercomputers/neuralsys/smith/flyVR/matrixStatic/behavioral_data/fly362/trial1.csv"
        
        try:
            df = pd.read_csv(file_path)
            
            # Assuming your camera is ~60 FPS. 60 frames * 10 seconds = 600 rows.
            # (If your camera is 30 FPS, change this to 300!)
            frames_to_plot = 60 * 10 
            subset = df.iloc[:frames_to_plot]
            
            # Extract x and y (columns 3 and 4 based on your earlier scripts)
            x_vals = subset.iloc[:, 3].values
            y_vals = subset.iloc[:, 4].values
            
            # --- 3. MAP DATA TO THE SCREEN ---
            # arena.c2p (Coordinates to Point) translates your 0-1000 data 
            # into Manim's internal video resolution coordinates
            points = [arena.c2p(x, y) for x, y in zip(x_vals, y_vals)]
            
            # Create the line object from those points
            trajectory = VMobject(color=YELLOW, stroke_width=2)
            trajectory.set_points_as_corners(points)
            
            # --- 4. ANIMATE THE FLIGHT ---
            # rate_func=linear ensures the fly moves at a constant playback speed
            self.play(Create(trajectory), run_time=10, rate_func=linear)
            
            # Hold the final image for 2 seconds before the video ends
            self.wait(2)
            
        except FileNotFoundError:
            # Fallback just in case Google Drive disconnected
            error_text = Text("Data file not found.\nCheck Drive mount!", color=RED).scale(0.8)
            self.play(Write(error_text))
            self.wait(2)
