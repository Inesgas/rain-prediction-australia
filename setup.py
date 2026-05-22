from setuptools import setup, find_packages

# Recursively finds all Python packages in the project and makes them available for import
setup(name="weather_project", version="0.1", packages=find_packages())

# Run "pip install -e ." in the terminal to install the project in editable mode.
# This allows importing modules from any directory within the project.