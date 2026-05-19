from setuptools import setup, find_packages

setup(
    name="clv-prediction",
    version="1.0.0",
    author="Kennedy Aineah",
    author_email="kennedyaineah26@gmail.com",
    description="Customer Lifetime Value Prediction Project",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Data Scientists",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.8",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.24.3",
        "pandas>=2.0.3",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.2",
        "seaborn>=0.12.2",
        "plotly>=5.15.0",
        "streamlit>=1.25.0",
        "joblib>=1.3.1",
    ],
)