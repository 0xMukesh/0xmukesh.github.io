import datetime
import json
from email.utils import format_datetime
from html.parser import HTMLParser
from xml.etree import ElementTree as ET

site = "https://mukesh.0xc84.fyi"
feed_title = "Mukesh"
feed_description = "Recreational programming musings"
items = []


# Ref: https://tedboy.github.io/python_stdlib/19_markup/htmlparser.html#example-html-parser-application
class BodyParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_body = False
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == "body":
            self.in_body = True
        elif self.in_body:
            self.parts.append(self.get_starttag_text())

    def handle_endtag(self, tag):
        if tag == "body":
            self.in_body = False
        elif self.in_body:
            self.parts.append(f"</{tag}>")

    def handle_data(self, data):
        if self.in_body:
            self.parts.append(data)


def generate_feed(kind, items):
    rss = ET.Element("rss", {"version": "2.0"})
    channel = ET.SubElement(rss, "channel")
    ET.SubElement(channel, "title").text = feed_title
    ET.SubElement(channel, "description").text = feed_description
    ET.SubElement(channel, "link").text = site
    channel.extend(items)

    ET.ElementTree(rss).write(f"./feeds/{kind}.xml", encoding="utf-8")


def extract_content(path):
    parser = BodyParser()
    with open("." + path, encoding="utf-8") as html:
        parser.feed(html.read())
        parser.close()
    return "".join(parser.parts)


def generate_blog_items():
    with open("./public/data/blogs.json", "r") as f:
        blogs = json.load(f)

    items = []

    for blog in blogs:
        item = ET.Element("item")
        ET.SubElement(item, "title").text = blog["title"]
        ET.SubElement(item, "description").text = blog["feed_description"]
        ET.SubElement(item, "link").text = f"{site}{blog['url']}"
        ET.SubElement(item, "pubDate").text = format_datetime(
            datetime.datetime.strptime(blog["date"], "%B %d, %Y").replace(
                tzinfo=datetime.UTC
            ),
            usegmt=True,
        )
        items.append(item)

    return items


def generate_micro_items():
    with open("./public/data/micros.json", "r") as f:
        micros = json.load(f)

    items = []

    for micro in micros:
        item = ET.Element("item")
        ET.SubElement(item, "title").text = micro["date"]
        ET.SubElement(item, "description").text = extract_content(micro["url"])
        ET.SubElement(item, "link").text = f"{site}{micro['url']}"
        ET.SubElement(item, "pubDate").text = format_datetime(
            datetime.datetime.strptime(
                micro["date"],
                "%B %d, %Y @ %H:%M",
            ).replace(tzinfo=datetime.UTC),
            usegmt=True,
        )

        items.append(item)

    return items


blogs = generate_blog_items()
micros = generate_micro_items()

generate_feed("all", [*blogs, *micros])
generate_feed("blog", blogs)
generate_feed("micro", micros)
