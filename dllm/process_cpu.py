"""CPU time summed over the threads of a retained, identity-checked Windows process."""
import ctypes
from ctypes import wintypes
from pathlib import Path

class ProcessCpu:
    def __init__(self,pid,executable):
        self.kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        self.kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];self.kernel.OpenProcess.restype=wintypes.HANDLE
        self.kernel.QueryFullProcessImageNameW.argtypes=[wintypes.HANDLE,wintypes.DWORD,wintypes.LPWSTR,ctypes.POINTER(wintypes.DWORD)]
        self.kernel.GetProcessTimes.argtypes=[wintypes.HANDLE,*[ctypes.POINTER(wintypes.FILETIME)]*4]
        self.kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        self.handle=self.kernel.OpenProcess(0x1000,False,pid)
        if not self.handle:raise ctypes.WinError(ctypes.get_last_error())
        value=ctypes.create_unicode_buffer(32768);size=wintypes.DWORD(len(value))
        if not self.kernel.QueryFullProcessImageNameW(self.handle,0,value,ctypes.byref(size)) or Path(value.value).resolve()!=Path(executable).resolve():
            self.close();raise ValueError('Process CPU counter target identity differs')
    def milliseconds(self):
        creation,exit,kernel,user=[wintypes.FILETIME() for _ in range(4)]
        if not self.kernel.GetProcessTimes(self.handle,*[ctypes.byref(x) for x in (creation,exit,kernel,user)]):raise ctypes.WinError(ctypes.get_last_error())
        ticks=sum((x.dwHighDateTime<<32)|x.dwLowDateTime for x in (kernel,user))
        return ticks/10000
    def close(self):
        if self.handle:self.kernel.CloseHandle(self.handle);self.handle=None
