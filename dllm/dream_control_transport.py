"""Measurement-only loopback clients. Never replay an ambiguous control request."""
import http.client
import io
import json
import threading
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import build_opener, ProxyHandler, Request

from measure_http import http_json

MODES=('urllib-default','urllib-direct','http-fresh','http-persistent')

class ControlTransport:
    def __init__(self,mode):
        if mode not in MODES:raise ValueError('Unknown control transport')
        self.mode=mode;self.connection=None;self.owner=None
        self.opener=build_opener(ProxyHandler({})) if mode=='urllib-direct' else None

    def __call__(self,uri,value=None,timeout=300):
        url=urlsplit(uri)
        if url.path not in ('/control','/status'):return http_json(uri,value,timeout)
        if url.scheme!='http' or url.hostname!='127.0.0.1' or url.port!=8087 or url.query:
            raise ValueError('Measurement transport only supports the owned loopback worker')
        if self.mode=='urllib-default':return http_json(uri,value,timeout)
        body=None if value is None else json.dumps(value).encode('utf-8')
        if self.opener is not None:
            with self.opener.open(Request(uri,data=body,headers={'Content-Type':'application/json'}),timeout=timeout) as response:
                return json.load(response)
        persistent=self.mode=='http-persistent'
        if persistent:
            current=threading.get_ident()
            if self.owner is not None and self.owner!=current:raise RuntimeError('Persistent control connection is single-threaded')
            self.owner=current
        conn=self.connection if persistent else None
        if conn is None:
            conn=http.client.HTTPConnection(url.hostname,url.port,timeout=timeout)
            if persistent:self.connection=conn
        try:
            conn.request('GET' if body is None else 'POST',url.path,body=body,headers={'Content-Type':'application/json'})
            response=conn.getresponse();data=response.read()
            if response.status!=200:raise HTTPError(uri,response.status,response.reason,response.headers,io.BytesIO(data))
            return json.loads(data)
        finally:
            if not persistent:conn.close()

    def close(self):
        if self.connection is not None:self.connection.close();self.connection=None
