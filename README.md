# SlopeLab Portable

Calculate rainfall infiltration and slope stability locally. Compare Bishop simplified, modified friction circle and Morgenstern–Price. The graphs track pore pressure, groundwater movement and factor of safety. Educational use only. Check warnings, including failed slip-circle calculations and tensile forces.

## First run on each computer

1. Install 64-bit [Python 3.12](https://www.python.org/downloads/). On Windows enable **Add Python to PATH** if offered. On Debian or Ubuntu install python3 and python3-venv.
2. In GitHub choose **Code → Download ZIP**. Extract the entire archive to a writable folder. Only people with access can download a private repo. You can also transfer a clean source ZIP directly.
3. Connect to the internet for the first setup. Follow the row for your operating system.

| Computer | Start from the extracted folder |
| --- | --- |
| Windows 10 or 11 | Double-click **run.bat**. |
| macOS | Open Terminal in the folder and run `sh run.command`. |
| Linux | Open a terminal in the folder and run `sh run.command`. |

The launcher creates .venv inside the project and installs the Python packages there. Keep the terminal open. If the browser does not open automatically, visit [the local app](http://127.0.0.1:8501). Stop with Ctrl+C. Use the same launcher on later runs, including offline. Each PC builds its own environment. Never transfer .venv between computers.

## Using the app

Edit the slope, strength and rain settings. Advanced mode adds soil depth, initial groundwater depth below the toe and post-rain time. Select **Run analysis**. Use Play, Pause and Reset to review the simulated water level and slip surface. Inspect seepage, run parameter sweeps and export results. The blue line shows the water table connected to the saturated base. The grey line shows the initial level.

The model solves vertical Richards flow in independent columns, with fixed bottom head and no lateral flow or tension cracks. It transfers pressure to circular slip surfaces. A minimum at the final time may warrant a longer simulation. No-rain results include the initial groundwater and suction. The dry ACADS comparison uses neither.

## Troubleshooting

- Port busy? Run `python start.py --port 8502` on Windows or `python3 start.py --port 8502` on macOS/Linux.
- For the simpler NumPy-only interface use `python start.py --lite` on Windows or `python3 start.py --lite` elsewhere. It may take a few seconds to compute the initial result.
- If setup fails check your internet connection and Python version. If you moved the folder, rename .venv to .venv-old and launch again.
- To check the installation after setup, run `.venv/bin/python -m unittest discover` and `.venv/bin/python check_streamlit.py`. On Windows use `.venv\Scripts\python.exe` instead.
