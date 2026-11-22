# AXL linear prediction demo

This AXL 0.2 program estimates the minutes required for a packaging run from the number of cartons, the time per carton, and fixed setup time. The example coefficients are illustrative.

On Windows 10 or 11, extract all files into the same directory and double-click `Run_Demo.cmd`. From PowerShell in that directory, run `.\AxlDemo.exe`. This Windows runner uses .NET Framework and supports the demo's scalar f64 arithmetic. It reads `predict.axl` and `inputs.json` each time. Its source is included as `AxlDemo.cs`.

For the original scalar and vector bootstrap, use Python 3 and run the following command in that directory.

```text
python axl_bootstrap.py predict.axl inputs.json
```

The sample input represents 120 cartons at 0.25 minutes each plus 8 minutes of setup. The expected output is `38.0`. To try another batch size, edit `cartons` in `inputs.json` and run the same command again.

The interpreter is the Python listing from Appendix A of the AXL 0.2 proposed specification. It runs locally using the Python standard library. This demo performs inference with supplied coefficients.
