from typing import List, Literal, Optional, Tuple, Union
import s3fs
import requests
from loguru import logger
import pandas as pd

import polars as pl
from asset.definitions import API_URL
from electera.components.data_processing.data_loader import DataLoader
from concurrent.futures import ThreadPoolExecutor


class FileSystem:
    instance = None

    def __new__(cls, client_kwargs, key, secret):
        """Create or return existing singleton instance."""
        if cls.instance is None:
            cls.instance = super().__new__(cls)
        return cls.instance

    def __init__(self, client_kwargs, key, secret):
        if not hasattr(self, "initialized"):
            s3_kwargs = {}
            if client_kwargs:
                s3_kwargs["endpoint_url"] = client_kwargs
            self.fs = s3fs.S3FileSystem(
                client_kwargs=s3_kwargs,
                key=key,
                secret=secret,
            )
            self.storage_options = {
                "aws_access_key_id": key,
                "aws_secret_access_key": secret,
                "aws_region": "us-east-1",
            }
            self.initialized = True

    @classmethod
    def is_initialized(cls):
        return cls.instance is not None and hasattr(cls.instance, "initialized")


def load_fs(client_kwargs, key, secret):
    return FileSystem(client_kwargs, key, secret)


def get_fs():
    if not FileSystem.is_initialized():
        raise ValueError("Call load_fs first!")

    return FileSystem.instance


def get_storage_options():
    if not FileSystem.is_initialized():
        raise ValueError("Call load_fs first!")

    return FileSystem.instance


def _convert_to_pandas(X: Union[pl.DataFrame, pd.DataFrame]):
    if isinstance(X, pl.DataFrame):
        return X.to_pandas()
    else:
        return X


def build_pres_table(df, election_type, years, parties):
    result_cols = {}
    for year in years:
        d = df.loc[df["annee"] == year].copy()
        if d.empty:
            continue
        pred = {"pvotepar": d["pvotepar_pred"].sum()}
        true = {"pvotepar": d["pvotepar_true"].sum()}
        for p in parties:
            pred[f"pvote{p}"] = d[f"pvote{p}_pred"].sum()
            true[f"pvote{p}"] = d[f"pvote{p}_true"].sum()
        result_cols[f"{year}_{election_type}_pred"] = pd.Series(pred)
        result_cols[f"{year}_{election_type}_true"] = pd.Series(true)
    return pd.DataFrame(result_cols)


class AppData:
    def __init__(self, data_path, version, tau, sample_data_path):
        self.tau = tau
        self.data_path = data_path
        self.version = version
        self.sample_data_path = sample_data_path

    def load_communes_list(self):
        return pd.read_csv("app/asset/communes2022.csv")

    def _make_api_request(self, endpoint: str, payload: dict):
        url = f"{API_URL}{endpoint}"
        response = requests.post(url, json=payload)
        response.raise_for_status()
        return response.json()

    def _load_result_s3(self, asset, year, election_type, trends, columns, filters):
        file_path = f"{self.data_path}/output/results/{asset}_{year}_{election_type}_{'_'.join(trends)}_{self.version}.parquet"
        element = DataLoader.load_dataset(
            file_path,
            fs=get_fs().fs,
            formate="parquet",
            columns=columns,
            filters=filters,
            engine="polars-pyarrow",
        )
        return _convert_to_pandas(element)

    def _load_explain_s3(self, asset, trends, year, election_type, columns, filters):
        collected_items = {}
        trends_ = [f"tau{trend}" for trend in trends] if self.tau else trends
        fs = get_fs().fs
        with ThreadPoolExecutor(max_workers=len(trends)) as executor:
            futures = [
                executor.submit(
                    self._load_trend,
                    fs,
                    self.version,
                    asset,
                    trend,
                    trends_,
                    year,
                    election_type,
                    columns,
                    filters,
                )
                for trend in trends
            ]
            for future in futures:
                trend, data = future.result()
                collected_items[trend] = data
        return collected_items

    def _load_data_sample_s3(self, asset, columns, filters):
        element = DataLoader.load_dataset(
            self.sample_data_path,
            fs=get_fs().fs,
            formate="parquet",
            columns=columns,
            filters=filters,
            engine="polars-pyarrow",
            hive_partitioning=True,
        )
        return _convert_to_pandas(element)

    def _load_trend(
        self,
        fs,
        version,
        asset: str,
        trend: str,
        trends_: list,
        year: int,
        election_type: str,
        columns,
        filters,
    ):
        """Load a single trend dataset."""
        file_path = f"{self.data_path}/output/explain/{asset}_{trends_}_{trend}_{year}_{election_type}_{version}.parquet"
        element = DataLoader.load_dataset(
            file_path,
            fs=fs,
            formate="parquet",
            columns=columns,
            filters=filters,
            engine="polars-pyarrow",
        )
        return trend, _convert_to_pandas(element)

    def load_explain(
        self,
        asset: Literal["feature_importance", "shap_values"],
        trends: List[str],
        year: int,
        election_type: Literal["leg", "pres", "ref"],
        columns: Optional[List] | None = None,
        filters: Optional[List[Tuple]] | None = None,
    ):
        try:
            payload = {
                "asset": asset,
                "trends": trends,
                "year": year,
                "election_type": election_type,
                "columns": columns,
                "filters": filters,
                "data_path": self.data_path,
                "model_version": self.version,
            }
            data = self._make_api_request("/data/explain", payload)
            # The API returns a dict of lists (JSON), we need to convert them to DataFrames
            processed_data = {trend: pd.DataFrame(df) for trend, df in data.items()}
            logger.info(f"{asset} loaded with success from API!")
            return processed_data

        except Exception as e:
            logger.warning(f"Failed to load {asset} from API: {e}. Falling back to S3.")
            data = self._load_explain_s3(
                asset, trends, year, election_type, columns, filters
            )
            logger.info(f"{asset} loaded with success from S3!")
            return data

    def load_result(
        self,
        asset: Literal["result_full", "result_synth"],
        trends: List[str],
        year: int,
        election_type: Literal["leg", "pres", "ref"],
        columns: Optional[List] | None = None,
        filters: Optional[List[Tuple]] | None = None,
    ):
        if self.tau:
            trends = [f"tau{trend}" for trend in trends]

        try:
            payload = {
                "asset": asset,
                "year": year,
                "election_type": election_type,
                "trends": trends,
                "columns": columns,
                "filters": filters,
                "data_path": self.data_path,
                "model_version": self.version,
            }
            data = self._make_api_request("/data/results", payload)
            element = pd.DataFrame(data)
            logger.info(f"{asset} loaded with success from API!")
        except Exception as e:
            logger.warning(f"Failed to load {asset} from API: {e}. Falling back to S3.")
            element = self._load_result_s3(
                asset, year, election_type, trends, columns, filters
            )
            logger.info(f"{asset} loaded with success from S3!")

        return element

    def load_backtest(
        self,
        years: list,
        election_type: str,
        trends: list,
        codecommune: str | None = None,
    ):
        trends_api = [f"tau{t}" for t in trends] if self.tau else list(trends)

        try:
            payload = {
                "years": years,
                "election_type": election_type,
                "trends": trends_api,
                "codecommune": codecommune,
                "data_path": self.data_path,
                "model_version": self.version,
            }
            data = self._make_api_request("/data/backtest", payload)
            element = pd.DataFrame(data).set_index("index")
            logger.info("backtest temporal data loaded with success from API!")
            return element
        except Exception as e:
            logger.warning(
                f"Failed to load backtest temporal data from API: {e}. Falling back to S3."
            )
            element = self._load_backtest_s3(
                years, election_type, trends_api, codecommune
            )
            logger.info("backtest temporal data loaded with success from S3!")
            return element

    def _load_backtest_s3(self, years, election_type, trends, codecommune):
        if codecommune:
            asset, columns, filters, axis = (
                "results_full",
                None,
                [("codecommune", "==", codecommune)],
                0,
            )
        else:
            asset = "results_synth"
            columns = {
                year: [
                    "index",
                    f"{year}_{election_type}_pred",
                    f"{year}_{election_type}_true",
                ]
                for year in years
            }
            filters, axis = None, 1

        results = []
        for year in years:
            X = self._load_result_s3(
                asset,
                year,
                election_type,
                trends,
                columns.get(year) if isinstance(columns, dict) else columns,
                filters,
            )
            if columns:
                X = X.set_index("index")
            if "annee" not in X.columns:
                X = X.copy()
                X["annee"] = year
            results.append(X)

        df = pd.concat(results, axis=axis) if results else None
        if df is None:
            return df

        if codecommune:
            parties = [
                t.replace("tau", "") if str(t).startswith("tau") else t for t in trends
            ]
            df = build_pres_table(df, election_type, years, parties)
        return df

    def load_data_sample(
        self,
        columns: Optional[List] | None = None,
        filters: Optional[List[Tuple]] | None = None,
        asset: Optional[str] | None = None,
        use_api: bool = True,
    ):
        if use_api:
            try:
                url = API_URL + "/data/sample"
                payload = {
                    "columns": list(columns) if isinstance(columns, set) else columns,
                    "filters": filters,
                    "asset_name": asset if asset is not None else "data",
                    "sample_data_path": self.sample_data_path,
                }
                response = requests.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                element = pd.DataFrame(data)
                logger.info(f"{asset} loaded with success from API!")
            except Exception as e:
                logger.warning(
                    f"Failed to load {asset} from API: {e}. Falling back to S3."
                )
                element = self._load_data_sample_s3(asset, columns, filters)
                logger.info(f"{asset} loaded with success from S3!")
        else:
            element = self._load_data_sample_s3(asset, columns, filters)
            logger.info(f"{asset} loaded with success from S3!")

        return element
