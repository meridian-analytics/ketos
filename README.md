Welcome to `Ketos`, a deep learning package for underwater acoustics.


# Documentation

Full documentation including code examples and Jupyter Notebook tutorials
can be found at [meridian-analytics.github.io/ketos](https://meridian-analytics.github.io/ketos).


# Installation 

```
pip install ketos
```


# Support

If you have any feedback for us, we would love to hear it. Please create an issue 
on the `Ketos GitHub repository <https://github.com/meridian-analytics/ketos>`_.


# Authors

Bruno Padovese, Fabio Frazao, Oliver Kirsebom


# Acknowledgements

Ketos was developed by the [MERIDIAN](http://meridian.cs.dal.ca/) data analytics team at the 
[Institute for Big Data Analytics](https://bigdata.cs.dal.ca/) at Dalhousie University. 
We are greatful to Amalis Riera and Francis Juanes at the University of Victoria, 
Kim Davies and Chris Taggart at Dalhousie University, and Kristen Kanes at Ocean Networks Canada 
for providing us with annotated acoustic data sets, which played a key role in the early phases 
of development. The first version of Ketos was released in April 2019. 


# License

[GNU GPLv3 license](https://www.gnu.org/licenses/) 


# Project status

Version 3 of Ketos was released in December 2026 as a beta version. 
We expect to have a stable version out by March 2027, including updated 
Jupyter Notebook tutorials and HTML documentation pages.


# Developer Notes

## New Releases

  1. On the main branch, increment the package version in [ketos/__init__.py](ketos/__init__.py)
  2. Update the [changelog](docs/source/versions/changelog.rst)
  3. Push the changes: `git push origin main`
  4. Tag the release with the version number: `git tag vX.Y.Z`
  3. Build the package: `python -m build`
  4. Publish the package to PyPi: `python -m twine upload dist/ketos-X.Y.Z.tar.gz`
  

## Datasets & Models

Datasets and models used in the Jupyter notebook tutorials are 
stored on [Hugging Face](https://huggingface.co/meridian-ketos).