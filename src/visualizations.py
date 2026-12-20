
import plotly.express as px
import pandas as pd


def histogram(df: pd.DataFrame, col: str, bins: int = 30, title: str = None):
    fig = px.histogram(df, x=col, nbins=bins, title=title or f"Distribution of {col}")
    fig.update_layout(bargap=0.05)
    return fig


def bar_chart(df: pd.DataFrame, x: str, y: str, title: str = None, horizontal: bool = False):
    if horizontal:
        fig = px.bar(df, x=y, y=x, orientation="h", title=title)
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
    else:
        fig = px.bar(df, x=x, y=y, title=title)

    (fig.update_yaxes if horizontal else fig.update_xaxes)(type="category")
    return fig


def pie_chart(df: pd.DataFrame, names: str, values: str, title: str = None):
    return px.pie(df, names=names, values=values, title=title)


def box_plot(df: pd.DataFrame, y: str, x: str = None, title: str = None):
    return px.box(df, y=y, x=x, title=title or f"Box plot of {y}")


def scatter_plot(df: pd.DataFrame, x: str, y: str, color: str = None, title: str = None):
    return px.scatter(df, x=x, y=y, color=color, opacity=0.5,
                      title=title or f"{y} vs {x}")


def line_chart(df: pd.DataFrame, x: str, y: str, title: str = None):
    return px.line(df, x=x, y=y, title=title, markers=True)


def heatmap(matrix: pd.DataFrame, title: str = None, color_scale: str = "RdBu_r",
            zmid: float = None):
   
    small = matrix.shape[0] <= 12 and matrix.shape[1] <= 12      # الأرقام جوّه الخلايا للمصفوفات الصغيرة بس
    fig = px.imshow(matrix, text_auto=".2f" if small else False,
                    aspect="auto", color_continuous_scale=color_scale,
                    color_continuous_midpoint=zmid, title=title)
    return fig


def correlation_heatmap(corr: pd.DataFrame):
    return heatmap(corr, title="Correlation Matrix", zmid=0)


def activity_heatmap(pivot: pd.DataFrame):
    return heatmap(pivot, title="Activity by weekday and hour",
                   color_scale="Blues")


def transitions_chart(trans: pd.DataFrame, top_n: int = 15):
    """أكتر انتقالات A -> B."""
    t = trans.head(top_n).copy()
    t["transition"] = t["from_item"].astype(str) + " → " + t["to_item"].astype(str)
    return bar_chart(t, "transition", "count",
                     title="Most frequent next-item transitions", horizontal=True)


def session_length_chart(dist: pd.DataFrame, max_len: int = 30):
    d = dist[dist["session_length"] <= max_len]
    return px.bar(d, x="session_length", y="n_sessions",
                  title=f"Distribution of session lengths (up to {max_len})")
